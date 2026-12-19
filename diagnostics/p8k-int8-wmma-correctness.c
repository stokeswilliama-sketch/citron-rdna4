// p8k-int8-wmma-correctness.c — exact INT8 coop-mat matmul correctness harness on RX 9070.
// Computes C = A*B (int8 x int8 -> int32) via native cooperative matrices (16x16x16, subgroup scope),
// bit-exact vs a CPU int64->int32 reference. Also exercises the FP32 per-element scale epilogue.
// Usage: harness <v0_rowmajor.spv> <v1_colmajor.spv> <v2_epilogue.spv>
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>

static void die(const char *w){ fprintf(stderr, "FAIL: %s\n", w); exit(2); }
static void check(VkResult r, const char *w){ if(r!=VK_SUCCESS){ fprintf(stderr,"VkResult %d: %s\n",(int)r,w); exit(2);} }

static uint32_t rng = 0x9E3779B9u;
static uint32_t xr(void){ uint32_t x=rng; x^=x<<13; x^=x>>17; x^=x<<5; rng=x; return x; }
static int8_t rnd_i8(void){ uint32_t r=xr(); if(r%97==0) return -128; if(r%97==1) return 127; return (int8_t)xr(); }

static VkPhysicalDevice g_pdev;
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t size; } Buf;
static uint32_t memtype_bits(uint32_t want, uint32_t allowed){
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g_pdev,&mp);
    for(uint32_t i=0;i<mp.memoryTypeCount;i++)
        if(((allowed>>i)&1u) && ((mp.memoryTypes[i].propertyFlags & want)==want)) return i;
    die("no suitable memory type"); return 0;
}
static Buf buf_create(VkDevice dev, size_t size){
    Buf b; b.size=size;
    VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=size,
        .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    check(vkCreateBuffer(dev,&bi,NULL,&b.buf),"create buffer");
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(dev,b.buf,&rq);
    VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=rq.size,
        .memoryTypeIndex=memtype_bits(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rq.memoryTypeBits)};
    check(vkAllocateMemory(dev,&ai,NULL,&b.mem),"alloc memory");
    check(vkBindBufferMemory(dev,b.buf,b.mem,0),"bind buffer");
    check(vkMapMemory(dev,b.mem,0,size,0,&b.map),"map memory");
    return b;
}
static void buf_write(Buf *b, const void *data){ memcpy(b->map, data, b->size); }
static void buf_read(Buf *b, void *out){ memcpy(out, b->map, b->size); }
static void buf_destroy(VkDevice dev, Buf *b){ if(b->buf){ vkDestroyBuffer(dev,b->buf,NULL); vkFreeMemory(dev,b->mem,NULL);} }

typedef struct { VkShaderModule sm; VkPipeline pipe; VkPipelineLayout pl; VkDescriptorSetLayout sl; } Pipe;

static VkDescriptorSetLayout make_set_layout(VkDevice dev, int variant){
    uint32_t n = (variant==2) ? 5 : 3;
    VkDescriptorSetLayoutBinding bindings[8];
    for(uint32_t i=0;i<n;i++){ bindings[i].binding=i; bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount=1; bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=n,.pBindings=bindings};
    VkDescriptorSetLayout sl; check(vkCreateDescriptorSetLayout(dev,&li,NULL,&sl),"set layout"); return sl;
}

static Pipe build_pipe(VkDevice dev, const uint8_t *spv, size_t len, int variant){
    Pipe p;
    VkShaderModuleCreateInfo smi={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=len,.pCode=(const uint32_t*)spv};
    check(vkCreateShaderModule(dev,&smi,NULL,&p.sm),"shader module");
    p.sl = make_set_layout(dev, variant);
    VkPushConstantRange pc={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.offset=0,.size=4*sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,&p.sl,.pushConstantRangeCount=1,&pc};
    check(vkCreatePipelineLayout(dev,&pli,NULL,&p.pl),"pipeline layout");
    VkComputePipelineCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module=p.sm; pi.stage.pName="main"; pi.layout=p.pl;
    check(vkCreateComputePipelines(dev,NULL,1,&pi,NULL,&p.pipe),"compute pipeline");
    return p;
}

static int run_case(VkDevice dev, VkQueue queue, Pipe *p, int variant, uint32_t M, uint32_t N, uint32_t K, int edge_mode, const char *tag){
    size_t nA = (size_t)M*K, nB = (size_t)K*N, nC = (size_t)M*N;
    int8_t *A = malloc(nA), *Blog = malloc(nB);
    for(size_t i=0;i<nA;i++) A[i]=rnd_i8();
    for(size_t i=0;i<nB;i++) Blog[i]=rnd_i8();
    if(edge_mode==1){ for(size_t i=0;i<nA;i++) A[i]=-128; for(size_t i=0;i<nB;i++) Blog[i]=-128; }
    float *scale=NULL; if(variant==2){ scale=malloc(nC*sizeof(float)); for(size_t i=0;i<nC;i++) scale[i]=0.5f+(float)(xr()%1000)/1000.0f; }

    Buf bA=buf_create(dev,nA), bB=buf_create(dev,nB);
    Buf bC=buf_create(dev, (variant==2)? nC*sizeof(float) : nC*sizeof(int32_t));
    Buf bScale={0}, bScratch={0};
    if(variant==2){ bScale=buf_create(dev,nC*sizeof(float)); bScratch=buf_create(dev,256u*((M/16)*(N/16))*sizeof(int32_t)); }
    int8_t *Bup=malloc(nB);
    if(variant==1){ for(uint32_t k=0;k<K;k++) for(uint32_t n=0;n<N;n++) Bup[n*K+k]=Blog[k*N+n]; }
    else memcpy(Bup,Blog,nB);
    buf_write(&bA,A); buf_write(&bB,Bup);
    if(variant==2) buf_write(&bScale,scale);
    memset(bC.map,0,bC.size);
    if(variant==2) memset(bScratch.map,0,bScratch.size);

    VkCommandPoolCreateInfo cpci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=0,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool cpool; check(vkCreateCommandPool(dev,&cpci,NULL,&cpool),"cmd pool");
    VkCommandBuffer cb; VkCommandBufferAllocateInfo cbi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cpool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    check(vkAllocateCommandBuffers(dev,&cbi,&cb),"alloc cmd");

    uint32_t ndesc=(variant==2)?8:6;
    VkDescriptorPoolSize ds={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,ndesc};
    VkDescriptorPoolCreateInfo pci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ds};
    VkDescriptorPool pool; check(vkCreateDescriptorPool(dev,&pci,NULL,&pool),"pool");
    VkDescriptorSetAllocateInfo dai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&p->sl};
    VkDescriptorSet set; check(vkAllocateDescriptorSets(dev,&dai,&set),"alloc set");

    VkDescriptorBufferInfo biA={bA.buf,0,VK_WHOLE_SIZE}, biB={bB.buf,0,VK_WHOLE_SIZE}, biC={bC.buf,0,VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bs, bc, bq;
    VkWriteDescriptorSet w[8] = {0}; uint32_t nw=0;
    #define WB(bind, bi) do{ w[nw].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[nw].pNext=NULL; w[nw].dstSet=set; w[nw].dstBinding=bind; w[nw].dstArrayElement=0; w[nw].descriptorCount=1; w[nw].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[nw].pBufferInfo=&bi; nw++; }while(0)
    WB(0,biA); WB(1,biB);
    if(variant==2){
        bs=(VkDescriptorBufferInfo){.buffer=bScale.buf,.offset=0,.range=VK_WHOLE_SIZE};
        bc=(VkDescriptorBufferInfo){.buffer=bC.buf,.offset=0,.range=VK_WHOLE_SIZE};
        bq=(VkDescriptorBufferInfo){.buffer=bScratch.buf,.offset=0,.range=VK_WHOLE_SIZE};
        WB(2,bs); WB(3,bc); WB(4,bq);
    }
    else WB(2,biC);
    #undef WB
    vkUpdateDescriptorSets(dev,nw,w,0,NULL);

    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cb,&bi),"begin");
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p->pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p->pl,0,1,&set,0,NULL);
    uint32_t params[4]={M,N,K,(M+15u)/16u};
    vkCmdPushConstants(cb,p->pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,params);
    vkCmdDispatch(cb, M/16u, N/16u, 1);
    check(vkEndCommandBuffer(cb),"end");
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb};
    check(vkQueueSubmit(queue,1,&si,NULL),"submit");
    check(vkQueueWaitIdle(queue),"wait idle");

    int ok = 1;
    if(variant==2){
        float *ref=malloc(nC*sizeof(float)), *got=malloc(nC*sizeof(float));
        for(uint32_t m=0;m<M;m++) for(uint32_t n=0;n<N;n++){
            int64_t s=0; for(uint32_t k=0;k<K;k++) s += (int64_t)A[m*K+k]*Blog[k*N+n];
            ref[m*N+n] = (float)(int32_t)s * scale[m*N+n];
        }
        buf_read(&bC, got);
        uint32_t mism=0;
        for(size_t i=0;i<nC;i++) if(got[i]!=ref[i]) mism++;
        ok = (mism==0);
        printf("%-34s M=%u N=%u K=%u  [%s]  %s  (%s, %u mismatches)\n", tag, M,N,K, edge_mode?"all-128":"random", ok?"PASS":"FAIL", mism? "mismatch":"exact", mism);
        if(!ok && nC>0) printf("   first mismatch got=%g ref=%g\n", (double)got[0], (double)ref[0]);
        free(ref); free(got);
    } else {
        int32_t *ref=malloc(nC*sizeof(int32_t)), *got=malloc(nC*sizeof(int32_t));
        for(uint32_t m=0;m<M;m++) for(uint32_t n=0;n<N;n++){
            int64_t s=0; for(uint32_t k=0;k<K;k++) s += (int64_t)A[m*K+k]*Blog[k*N+n];
            ref[m*N+n]=(int32_t)s;
        }
        buf_read(&bC, got);
        uint32_t mism=0;
        for(size_t i=0;i<nC;i++) if(got[i]!=ref[i]) mism++;
        printf("%-34s M=%u N=%u K=%u  [%s]  %s  (%s)\n", tag, M,N,K, edge_mode?"all-128":"random", ok?"PASS":"FAIL", mism? "mismatch":"exact");
        if(mism) printf("   %u/%zu mismatches\n", mism, nC);
        free(ref); free(got);
    }
    free(A); free(Blog); free(Bup); free(scale);
    vkDestroyDescriptorPool(dev,pool,NULL);
    vkDestroyCommandPool(dev,cpool,NULL);
    buf_destroy(dev,&bA); buf_destroy(dev,&bB); buf_destroy(dev,&bC);
    if(variant==2){ buf_destroy(dev,&bScale); buf_destroy(dev,&bScratch); }
    return ok;
}

static uint8_t *read_file(const char *path, size_t *len){
    FILE *f=fopen(path,"rb"); if(!f) die("open spv failed");
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    uint8_t *b=malloc(n); if(fread(b,1,n,f)!=(size_t)n) die("read spv"); fclose(f); *len=(size_t)n; return b;
}

int main(int argc, char **argv){
    if(argc!=4){ fprintf(stderr,"usage: %s v0.spv v1.spv v2.spv\n",argv[0]); return 2; }
    size_t l0,l1,l2;
    uint8_t *s0=read_file(argv[1],&l0), *s1=read_file(argv[2],&l1), *s2=read_file(argv[3],&l2);

    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance inst; check(vkCreateInstance(&ci,NULL,&inst),"instance");

    uint32_t nd=0; check(vkEnumeratePhysicalDevices(inst,&nd,NULL),"count dev");
    VkPhysicalDevice *devs=malloc(nd*sizeof(*devs)); check(vkEnumeratePhysicalDevices(inst,&nd,devs),"enum dev");
    VkPhysicalDevice gpu=NULL;
    for(uint32_t i=0;i<nd;i++){ VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devs[i],&p);
        if(p.vendorID==0x1002 && p.deviceID==0x7550 && p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){ gpu=devs[i]; printf("device=%s index=%u\n",p.deviceName,i); break; } }
    if(!gpu) die("RX 9070 (0x7550) not found");
    g_pdev=gpu;

    uint32_t qn=0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&qn,NULL);
    VkQueueFamilyProperties *qfs=calloc(qn,sizeof(*qfs));
    if(!qfs) die("oom");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&qn,qfs);
    uint32_t best=0;
    for(uint32_t i=0;i<qn;i++) if((qfs[i].queueFlags&VK_QUEUE_COMPUTE_BIT) && !(qfs[best].queueFlags&VK_QUEUE_COMPUTE_BIT)) best=i;
    if(!(qfs[best].queueFlags&VK_QUEUE_COMPUTE_BIT)) { printf("FAIL: no compute queue family\n"); return 2; }
    printf("using compute queue family %u (of %u)\n", best, qn);
    free(qfs);
    float prio=1.0f;
    VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=best,.queueCount=1,.pQueuePriorities=&prio};

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matfeat={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,.cooperativeMatrix=VK_TRUE};
    VkPhysicalDeviceVulkan13Features v13={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.pNext=&matfeat};
    VkPhysicalDeviceVulkan12Features v12={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.pNext=&v13,.shaderInt8=VK_TRUE,.storageBuffer8BitAccess=VK_TRUE};
    VkPhysicalDeviceFeatures2 f2={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&v12};
    const char *exts[]={"VK_KHR_cooperative_matrix"};
    VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f2,.queueCreateInfoCount=1,&qci,.pEnabledFeatures=NULL,.enabledExtensionCount=1,.ppEnabledExtensionNames=exts};
    VkDevice dev; check(vkCreateDevice(gpu,&dci,NULL,&dev),"create device");
    VkQueue queue; vkGetDeviceQueue(dev,best,0,&queue);

    Pipe pipes[3];
    pipes[0]=build_pipe(dev,s0,l0,0);
    pipes[1]=build_pipe(dev,s1,l1,1);
    pipes[2]=build_pipe(dev,s2,l2,2);

    struct { int variant; uint32_t M,N,K; int edge; const char *tag; } cases[] = {
        {0,16,16,16,0,"16x16x16 rowB"},
        {1,16,16,16,0,"16x16x16 colB"},
        {0,16,16,32,0,"16x16x32 rowB K32"},
        {1,16,16,32,0,"16x16x32 colB K32"},
        {0,32,32,32,0,"32x32x32 rowB multi-tile"},
        {1,32,32,32,0,"32x32x32 colB multi-tile"},
        {0,16,16,16,1,"16x16x16 all-minus128"},
        {2,16,16,32,0,"16x16x32 epilogue"},
        {2,32,32,32,0,"32x32x32 epilogue multi-tile"},
    };
    uint32_t total=(uint32_t)(sizeof(cases)/sizeof(cases[0]));
    int pass=0;
    for(uint32_t i=0;i<total;i++) if(run_case(dev,queue,&pipes[cases[i].variant],cases[i].variant,cases[i].M,cases[i].N,cases[i].K,cases[i].edge,cases[i].tag)) pass++;
    printf("\nRESULT: %d/%u cases passed\n", pass, total);
    vkDestroyDevice(dev,NULL); vkDestroyInstance(inst,NULL);
    return pass==(int)total ? 0 : 1;
}