
The objective of this guide is to thoroughly describe all the steps required to install CIANNA with all the compute capabilities over a fresh Ubuntu 20.04 LTS install.

*This guide is not a replacement for the [Installation instructions](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions) wiki page, which contains more details on some points and presents the installation process in a more generic way. Please read it first or have it along while following this guide.*

## System info

For this guide we used a desktop workstation equipped with the following hardware:
* An [AMD Ryzen 9 5900X](https://www.techpowerup.com/cpu-specs/ryzen-9-5900x.c2363) CPU (a 12-core/24-thread)
* An [NVIDIA RTX 3090 FE](https://www.techpowerup.com/gpu-specs/geforce-rtx-3090.c3622) GPU (with 24 GB of GDDR6X-VRAM, gen. Ampere)
* 128 GB of system memory (DDR4 3600 MT/s - CL16)

*We acknowledge that it is already a high-end system that might not represent the usual astrophysicist workstation. It is also still far off a large compute GPU server. Therefore, some information presented in this guide are likely to not match with your system, but it should still represent the installation process relatively well.* 

## Ubuntu Installation

We used the latest [Ubuntu 20.04 LTS](https://releases.ubuntu.com/20.04/) image available at the time (ubuntu-20.04.4-desktop-amd64.iso dated from 2022-02-23).

During the installation process we advise to accept to update during install and the installation of third-party software. This will result in a more stable system at first startup with an already installed NVIDIA graphical driver (that we will manually update later).

![Screenshot from 2022-03-23 13-38-42|width=400px](https://user-images.githubusercontent.com/21009408/159964238-564af9f1-e4c6-411c-840a-dd953381d2fa.png)

At the first system startup (after 1 or 2 min), the Software Updater will prompt to update the system and restart, which is strongly advised.

![Screenshot from 2022-03-23 15-30-05](https://user-images.githubusercontent.com/21009408/159966363-a9223a49-3ece-40a5-a075-62a980d6b477.png)

After restarting the system we manually check that everything is up to date through the package manager in console with:

```
sudo apt update
sudo apt upgrade
```
*It might require an other reboot if some package are updated*

## Cloning CIANNA and install NAIV dependencies



