

**A. Core Vulkan development tools**

```
sudo apt update

sudo apt install -y \
    vulkan-tools \
    vulkan-validationlayers \
    libvulkan-dev \
    glslang-tools \
    glslc \
    spirv-tools \
    spirv-headers \
    libshaderc-dev \
    glslang-dev
```



### **B. Compiler development and source build tools**

These are useful if the Ubuntu packages contain an older compiler and we need to build a corrected version.

```
sudo apt install -y \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    git \
    python3 \
    python3-venv \
    clang \
    llvm \
    lld \
    gdb \
    ccache
```


### **Static analysis tools**

```
sudo apt install -y \
    clang-tidy \
    cppcheck \
    shellcheck
```


### **D. Vulkan profiling and debugging — optional**

```
sudo apt install -y renderdoc
```



```
echo "=== Operating System ==="
cat /etc/os-release

echo "=== Executable Availability ==="

for tool in \
    glslc \
    glslangValidator \
    glslang \
    spirv-as \
    spirv-val \
    spirv-dis \
    spirv-opt \
    spirv-link \
    vulkaninfo \
    gcc \
    g++ \
    clang \
    clang-tidy \
    llvm-objdump \
    cmake \
    ninja \
    ruby \
    python3 \
    cppcheck \
    shellcheck \
    slangc
do
    if command -v "$tool" >/dev/null 2>&1; then
        printf "%-22s %s\n" \
            "$tool" "$(command -v "$tool")"
    else
        printf "%-22s MISSING\n" "$tool"
    fi
done

echo "=== Compiler Versions ==="

glslc --version
glslangValidator --version
spirv-as --version
spirv-val --version
spirv-opt --version

echo "=== Native Compiler Versions ==="

clang --version
llvm-objdump --version
cmake --version
ninja --version
ruby --version

echo "=== Vulkan Packages ==="

dpkg-query -W \
    glslc \
    glslang-tools \
    glslang-dev \
    spirv-tools \
    spirv-headers \
    libshaderc-dev \
    libvulkan-dev \
    libvulkan1 \
    mesa-vulkan-drivers \
    vulkan-validationlayers \
    vulkan-tools

echo "=== Available Package Versions ==="

apt-cache policy \
    glslc \
    glslang-tools \
    spirv-tools \
    libshaderc-dev \
    mesa-vulkan-drivers

echo "=== Compiler Path Conflicts ==="

type -a glslc
type -a glslangValidator
type -a spirv-val

echo "=== Shaderc Dependencies ==="

ldd "$(command -v glslc)"

echo "=== Vulkan Development Version ==="

pkg-config --modversion vulkan
```
