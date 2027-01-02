简介与环境配置
==================

简介
--------

CUDA（Compute Unified Device Architecture）是 NVIDIA 的通用 GPU 并行计算平台和编程模型，可以使用 C/C++ 等语言编写在 NVIDIA GPU 上执行的 kernel。典型程序由主机（host）与设备（device）协作完成：主机负责控制流程和内存分配，把输入数据通过 ``cudaMemcpy`` 拷贝到 GPU，kernel 以 grid/block/thread 的层级并行执行，最后由主机取回计算结果。

CUDA 软件栈从下到上大致为：

+ NVIDIA 驱动：包含内核态驱动和用户态 CUDA driver
+ CUDA Runtime / Driver API：应用程序调用的编程接口
+ CUDA Toolkit：``nvcc`` 编译器、性能分析工具、数学库等
+ 上层框架与加速库：PyTorch、cuBLAS、cuDNN、NCCL 等

层与层之间是调用依赖关系，越靠下越稳定、越靠上越易变：

.. container:: mermaid-narrow

   .. mermaid:: _static/cuda_stack.mmd

运行 CUDA 程序至少需要驱动和 runtime，开发 CUDA 程序则需要安装 Toolkit。各版本软件栈的对应关系可参考 https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html 。

本手册面向实战，配套示例源码位于仓库根目录的 ``examples/`` 下，可先用 ``make -C examples run`` 验证环境。关于编译器和运行时内部机制可参考工作区中的 ``deep_dive_into_cuda``，关于 GPU 硬件架构可参考 ``gpu_internal``。GPU 的硬件结构见 :doc:`basics`，编译选项与 ``nvcc`` 用法见 :doc:`api`。

.. admonition:: 旁注 · 名字的由来与三条路线
   :class: aside

   CUDA 全称 Compute Unified Device Architecture，2006 年底随 G80 架构（GeForce 8800 GTX）正式发布。在这之前，用 GPU 做通用计算要靠图形 API"绕路"：把数据假装成纹理，把计算伪装成渲染一遍画面。CUDA 的意义在于给了 GPU 一套真正的 C 语言编程接口，从此 GPU 计算不再需要懂图形学。

   同一年代还有两个竞争者走向不同结局：OpenCL 由 Apple 提出、2008 年交由 Khronos 标准化，胜在跨厂商但生态分散；微软的 DirectCompute 绑定 Windows。CUDA 只支持自家硬件，却因为工具链、数学库和调试器长期领先，成了事实标准——这也是今天"换 GPU 容易、换 CUDA 生态难"的由来。

   作者团队里值得记住的是 Ian Buck：他在斯坦福做的 Brook 语言（用流式数据并行扩展 C）是 CUDA 的直接前身，2004 年加入 NVIDIA 后把这套思路做成了产品。

CUDA开发环境配置
--------------------

CUDA基础软件栈由 ``CUDA driver`` （包括GPU kernel mode driver和CUDA usermode driver）、 ``CUDA Toolkit`` 和 ``runtime`` 组成。
要运行CUDA程序，至少要有 ``CUDA driver`` 和 ``CUDA runtime`` ，要开发CUDA程序，还要有 ``CUDA Toolkit``

Linux下CUDA开发环境配置
````````````````````````````````````````````````

**首先查看是否有NVIDIA显卡**：

.. code-block:: bash

    lspci | grep VGA

如果输出中发现 ``NVIDIA`` 字样，说明系统识别到了NVIDIA的GPU硬件，例如：

.. code-block:: bash

    00:02.0 VGA compatible controller: Intel Corporation CometLake-S GT2 [UHD Graphics 630] (rev 03)
    01:00.0 VGA compatible controller: NVIDIA Corporation TU117M [GeForce GTX 1650 Mobile / Max-Q] (rev a1)

然后查看对应的型号是否支持CUDA [#cuda_gpus]_，
不同Linux环境的下CUDA的安装可以参考：https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html

**Ubuntu/Debian环境安装CUDA**:

添加contrib源：（只有debian需要执行这一步）

.. code-block:: bash

    sudo apt install software-properties-common
    sudo add-apt-repository contrib

添加GPG key：

.. code-block:: bash

    #参考：https://developer.nvidia.com/cuda-downloads?target_os=Linux&target_arch=x86_64&Distribution=Debian&target_version=12&target_type=deb_network
    distro=ubuntu2204 #或debian12
    arch=x86_64
    version=1.1-1
    wget https://developer.download.nvidia.com/compute/cuda/repos/$distro/$arch/cuda-keyring_${version}_all.deb
    sudo dpkg -i cuda-keyring_${version}_all.deb

安装：

.. code-block:: bash

    sudo apt update
    sudo apt install -y linux-headers-$(uname -r)
    sudo apt install -y nvidia-kernel-open-dkms
    sudo apt -y install cuda  #安装软件源中最新版本的CUDA软件栈

软件源中也包含了 ``cuDNN``，可以同时安装

也可以下载独立安装包进行安装，以 CUDA 12.4 为例（其他版本替换版本号即可）：

.. code-block:: bash

    wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.15_linux.run
    sudo sh cuda_12.4.0_550.54.15_linux.run

**设置环境变量**

安装完成之后设置 ``CUDA_HOME`` 环境变量，指向cuda安装目录，并设置 ``PATH`` 和 ``LD_LIBRARY_PATH`` 环境变量：

.. code-block:: bash

    export CUDA_HOME=/usr/local/cuda
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$LD_LIBRARY_PATH

上面的命令可以写入 ``~/.bashrc`` 或 ``/etc/profile.d/cuda.sh`` 以便每次登录自动生效。

执行 ``nvcc --version`` 查看是否安装成功，典型输出如下：

.. code-block:: bash

    nvcc: NVIDIA (R) Cuda compiler driver
    Copyright (c) 2005-2024 NVIDIA Corporation
    Built on Thu_Mar_28_02:18:24_PDT_2024
    Cuda compilation tools, release 12.4, V12.4.131
    Build cuda_12.4.r12.4/compiler.34097967_0

安装 ``nvidia-smi``，用 ``nvidia-smi`` 查看GPU信息，典型的输出如下：

.. code-block:: bash

    +-----------------------------------------------------------------------------------------+
    | NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
    |-----------------------------------------+------------------------+----------------------+
    | GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
    | Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
    |                                         |                        |               MIG M. |
    |=========================================+========================+======================|
    |   0  NVIDIA GeForce GTX 1650        On  |   00000000:01:00.0 Off |                  N/A |
    | N/A   41C    P8              2W /   50W |       5MiB /   4096MiB |      0%      Default |
    |                                         |                        |                  N/A |
    +-----------------------------------------+------------------------+----------------------+

    +-----------------------------------------------------------------------------------------+
    | Processes:                                                                              |
    |  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
    |        ID   ID                                                               Usage      |
    |=========================================================================================|
    |    0   N/A  N/A      1818      G   /usr/lib/xorg/Xorg                              4MiB |
    +-----------------------------------------------------------------------------------------+

注意CUDA需要和特定版本的驱动、编译器结合使用，版本不匹配可能会出问题, 参考CUDA Compatibility [#CUDA_Compatibility]_ 和 Support Matrix [#cudnn_support]_，以安装正确的gcc/CUDA/cuDNN版本组合。

.. admonition:: 旁注 · 从 Tesla 到统一工具链
   :class: aside

   2007 年 NVIDIA 把面向计算的显卡单独命名为 Tesla，与消费级的 GeForce、专业图形的 Quadro 并列。三者共用同一套 CUDA toolkit 与 ``nvcc`` ：装一次 toolkit，GeForce 也能编出数据中心那份代码，差别只在硬件能力，比如 FP64 的比例、显存容量与 ECC。

   这个选择让 CUDA 的入门门槛压得很低，代价是版本耦合：驱动、toolkit、cuDNN 三者要按官方矩阵对齐，跨版本混搭往往能编过却跑不对。

   所以上一段强调的"版本组合"不是配置洁癖——统一工具链是 CUDA 生态最大的优势，也顺带成了它最常见的故障源。

参考：

.. [#cuda_gpus] https://developer.nvidia.com/cuda-gpus
.. [#CUDA_Compatibility] https://docs.nvidia.com/deploy/cuda-compatibility/index.html
.. [#cudnn_support] https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html

CUDA IDE环境
````````````````````````````````````````````````

Linux下的CUDA IDE环境：

#. VS Code + Nsight Visual Studio Code Edition 插件
#. CLion（推荐）

CLion配置CUDA编译：

文件->设置->构建、执行、部署->cmake

然后点击环境，假设cuda安装在 `/usr/local/cuda` 目录下，将以下环境变量添加到环境里即可：

.. code-block:: bash

    PATH=/usr/local/cuda/bin:/usr/bin

Windows下CUDA开发环境配置
````````````````````````````````````````````````

Windows：使用 Visual Studio 和 CUDA Toolkit（例如 VS 2022 + CUDA 12/13，具体版本组合需参考 Support Matrix）
安装完成后，在系统的环境变量里可以看到，CUDA自动添加了以下环境变量：

.. code-block:: powershell

    CUDA_PATH
    CUDA_PATH_V12_4   # 末尾数字对应当前安装的CUDA版本

并且已经将以下路径添加到了PATH：

.. code-block:: powershell

    %CUDA_PATH%\bin
    %CUDA_PATH%\libnvvp

若安装目录下存在 ``%CUDA_PATH%\extras\demo_suite``，可在终端分别运行 ``deviceQuery.exe`` 和 ``bandwidthTest.exe`` ，若输出结果均为 PASS，表明CUDA已经安装成功；若没有该目录，可按 :doc:`basics` 编译 cuda-samples 中的对应示例。

例子：

在VS中新建一个CUDA项目，然后会自动产生一个 ``kernel.cu`` 文件，直接生成解决方案，然后运行，
这是一个矢量加法的例子。使用较旧的 Visual Studio 或在中文代码页（936）下编译时，可能遇到如下所示的C4819警告：

.. code-block:: bash

    warning C4819:The file contains a character that cannot be represented in the current
    codepage (936). Save the file in Unicode format to prevent data loss；

这个警告的意思是：在该文件中有一个或多个字符不是Unicode字符。要求把这个字符变成Unicode字符防止数据丢失。这个警告跟代码本身无关，不会影响代码运行，但刷屏的warning使得对程序debug变得困难起来。

解决方法：在 项目->属性 -> 配置属性 -> CUDA C/C++ ->Command Line的“其他选项”中添加：

.. code-block:: bash

    -Xcompiler "/wd 4819"

cuDNN离线安装
````````````````````````````````````````````````

下载安装包（需要先注册登录nvidia账号）

.. code-block:: bash
    :linenos:

    tar -xvf cudnn-linux-x86_64-*.tar.xz
    sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include
    sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64
    sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*

pip安装cuda-python相关包
````````````````````````````````````````````````

https://pypi.org/search/?q=nvidia

以 CUDA 12 为例，常用的包有（CUDA 13 对应 ``-cu13`` 后缀，也可以用 ``pip install cuda-python`` 安装官方 Python 绑定）：

.. code-block:: bash
    :linenos:

    nvidia-cublas-cu12
    nvidia-cuda-nvrtc-cu12
    nvidia-cuda-runtime-cu12
    nvidia-cudnn-cu12
    nvidia-cuda-nvcc-cu12

常用工具命令
````````````````````````````````````````````````

编译器和二进制分析工具：

#. nvcc
#. cuda-gdb
#. cu++filt
#. cuobjdump
#. nvdisasm
#. compute-sanitizer

性能分析：

#. nsys
#. ncu

.. admonition:: 旁注 · 找不到 nvprof 是正常的
   :class: aside

   照着十几年前的教程装完环境，第一件事往往是找 ``nvprof`` ——它已经没有了：CUDA 10 起被标记废弃，CUDA 11 起彻底移除。取而代之的是两个分工明确的工具，``nsys`` 看整条时间线、``ncu`` 钻单个 kernel，这也是上面列表里只列这两个的原因。工具为什么会被拆开，见 :doc:`performance` 的性能分析工具一节。

GPU查看和设置：

#. nvidia-smi
#. nvidia-settings

``nvidia-smi`` 命令

.. code-block:: bash

    nvidia-smi topo -m          #查看GPU和CPU和拓扑连接方式
    nvidia-smi -L               #列出所有GPU设备
    nvidia-smi --help-query-gpu #查看--query-gpu的所有可选参数
    nvidia-smi -q -d CLOCK -i 0 #查看时钟频率

多个查询：

.. code-block:: bash

    nvidia-smi --query-gpu=timestamp,name,pci.bus_id,driver_version,pstate,pcie.link.gen.max,\
        pcie.link.gen.current,temperature.gpu,utilization.gpu,\
        utilization.memory,memory.total,memory.free,memory.used --format=csv -l 1

参考：

+ `NVIDIA CUDA Installation Guide for Linux <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/>`_
+ `Explained Output of Nvidia-smi Utility <https://medium.com/analytics-vidhya/explained-output-of-nvidia-smi-utility-fc4fbee3b124>`_
+ `nvidia-smi Cheat Sheet <https://www.seimaxim.com/kb/gpu/nvidia-smi-cheat-sheet>`_
+ `GPU Management and Monitoring <https://xcat-docs.readthedocs.io/en/2.16.2/advanced/gpu/nvidia/management.html>`_
+ https://docs.nvidia.com/nsight-compute/ProfilingGuide/#

``nvidia-settings`` 命令：

.. code-block:: bash

    nvidia-settings -q gpus -t #查询GPU的数目
    nvidia-settings -q CUDACores -t #查询GPU中CUDA core的数目
    nvidia-settings -q PCIEGen -t #查看PCIE接口
    nvidia-settings -q GpuUUID -t #查看GPU的uuid
