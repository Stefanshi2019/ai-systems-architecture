# Home Windows PC → Linux CUDA & Remote GPU Server Setup Checklist

Turn your personal Windows PC (with an NVIDIA GPU) into a Linux CUDA development box (`nvcc`, PyTorch, Triton, `nsys`, `ncu`) that you can also access from your MacBook browser via **VS Code Remote Tunnels** (pure HTTPS, no SSH required).

Estimated time: **~30–45 minutes**.

---

## Phase 1 — Windows Host Setup

### 1. Update the NVIDIA Windows Driver
- Install the latest **NVIDIA Game Ready or Studio Driver** for Windows from [nvidia.com/drivers](https://www.nvidia.com/drivers/).
- **Important:** This Windows driver automatically provides GPU passthrough (`libcuda.so`) into WSL2. You will **never** install a Linux GPU driver inside WSL2.

### 2. Enable GPU Performance Counters (Required for `ncu`)
1. Right-click the Windows desktop → open **NVIDIA Control Panel**.
2. In the top menu bar, click **Desktop** → check **Enable Developer Settings**.
3. In the left sidebar, open **Developer → Manage GPU Performance Counters**.
4. Select **Allow access to the GPU performance counters to all users** → click **Apply**.

### 3. Install WSL2 + Ubuntu 24.04
Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu-24.04
wsl --update
```

Reboot Windows when prompted. After reboot, Ubuntu will open and ask you to create a Linux username and password.

*(Optional sanity check in PowerShell: `wsl -l -v` should show `Ubuntu-24.04` on **VERSION 2**.)*

### 4. Verify GPU Passthrough inside Ubuntu
Open **Ubuntu 24.04** and run:

```bash
nvidia-smi
```

- **Success:** You see your NVIDIA GPU model, driver version, and max supported CUDA version (top right).
- **If it fails:** Update your Windows NVIDIA driver and run `wsl --shutdown` in PowerShell, then reopen Ubuntu.

---

## Phase 2 — CUDA Toolkit, `nsys`, `ncu` & Python (Inside Ubuntu WSL2)

### 5. Install Build Tools & CUDA Toolkit (Driver-Free)
Run inside Ubuntu WSL2:

```bash
sudo apt-get update && sudo apt-get install -y build-essential curl git wget

# Add NVIDIA's official Ubuntu 24.04 CUDA repo
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install ONLY cuda-toolkit (includes nvcc, nsys, ncu — NO Linux driver!)
sudo apt-get install -y cuda-toolkit
```

> **WARNING:** Never install `cuda`, `cuda-drivers`, or `nvidia-open` inside WSL2 — they will overwrite the Windows GPU driver passthrough. Always use `cuda-toolkit` (or a pinned version like `cuda-toolkit-12-8` if your Windows driver's max CUDA version shown in `nvidia-smi` is older than the latest toolkit).

Add CUDA binaries to your `PATH` (check the installed version under `/usr/local/cuda`):

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
source ~/.bashrc
```

Verify the toolchain:

```bash
nvcc --version
nsys --version
ncu --version
```

### 6. Set Up `uv`, Your Repo, PyTorch CUDA & Triton
```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# Clone your repo (replace with your actual GitHub URL)
git clone <your-ai-systems-architecture-repo-url>
cd ai-systems-architecture

# Create venv and install PyTorch with CUDA + profiling/notebook tools
uv venv
source .venv/bin/activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install triton pytest jupyterlab matplotlib
```

*(If your CUDA toolkit is 12.8+ or 13.x, you can pick the matching wheel index from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).)*

### 7. End-to-End GPU + `ncu` Verification Test
Run these two quick checks inside your `.venv`:

```bash
# Check 1: PyTorch sees your GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"

# Check 2: Nsight Compute (ncu) can read hardware performance counters
ncu --launch-count 1 python -c "import torch; x = torch.randn(1024, 1024, device='cuda'); y = x @ x; torch.cuda.synchronize()"
```

- **Success:** `ncu` prints a kernel metrics summary (SM throughput, memory throughput, duration) with no `ERR_NVGPUCTRPERM` error.
- **If you see `ERR_NVGPUCTRPERM`:** Re-check Step 2 in Windows NVIDIA Control Panel, then reboot Windows once.

---

## Phase 3 — Turn Your PC into a Remote "Cloud Server" (VS Code Tunnel)

This lets you connect from your MacBook browser (`https://vscode.dev`) over HTTPS — no SSH, no port forwarding, nothing installed on your MacBook.

### 8. Enable `systemd` in WSL2
Inside Ubuntu WSL2:

```bash
sudo tee /etc/wsl.conf > /dev/null <<'EOF'
[boot]
systemd=true
EOF
```

In Windows PowerShell, restart WSL2 so `systemd` takes effect:

```powershell
wsl --shutdown
```

Reopen Ubuntu and confirm `systemctl is-system-running` prints `running` or `degraded`.

### 9. Install the Standalone VS Code CLI & Register a Persistent Tunnel
Inside Ubuntu WSL2:

```bash
curl -fL 'https://code.visualstudio.com/sha/download?build=stable&os=cli-alpine-x64' --output /tmp/vscode-cli.tar.gz
tar -xf /tmp/vscode-cli.tar.gz -C /tmp
sudo mv /tmp/code /usr/local/bin/code-cli
rm /tmp/vscode-cli.tar.gz

# Authenticate with GitHub and install as a background service
code-cli tunnel user login --provider github
code-cli tunnel service install --accept-server-license-terms --name home-gpu
sudo loginctl enable-linger "$USER"
```

*(Using the binary name `code-cli` avoids clashing with Windows VS Code's `code` command if you also install VS Code Desktop on Windows.)*

Check status:

```bash
code-cli tunnel status
```

### 10. Keep Windows & WSL2 Awake When Away
1. **Windows Power Settings:** Settings → System → Power & Battery → set **Put my device to sleep** to **Never** (when plugged in).
2. **Keep WSL2 running after closing the terminal:** WSL2 automatically shuts down idle distros if no interactive terminal is open. Either leave one minimized Ubuntu terminal open, or run this once in PowerShell after booting Windows:
   ```powershell
   wsl -d Ubuntu-24.04 --exec dbus-launch true
   ```

### 11. Connect From Your MacBook
1. Open **`https://vscode.dev/tunnel/home-gpu`** (or `https://vscode.dev` → Command Palette `Cmd+Shift+P` → **Remote Tunnels: Connect to Tunnel...**).
2. Sign in with the same **GitHub** account.
3. Open your `ai-systems-architecture` folder — the integrated terminal runs natively inside Ubuntu WSL2 with full GPU, `nvcc`, `nsys`, and `ncu` access.

> **Optional tip for inspecting `ncu` reports visually:** Run `ncu -o profile_report python your_script.py` on your home PC, download `profile_report.ncu-rep`, and open it in the free **NVIDIA Nsight Compute GUI** on your MacBook (or directly on your Windows PC).

---

## Quick Troubleshooting Reference

| Symptom | Likely Cause & Fix |
| :--- | :--- |
| `nvidia-smi` fails in WSL2 | Windows NVIDIA driver too old, or Linux driver accidentally installed inside WSL2. Update Windows driver and never install `cuda-drivers`/`nvidia-open` in WSL. |
| `ncu` fails with `ERR_NVGPUCTRPERM` | Enable *Allow access to GPU performance counters to all users* in Windows NVIDIA Control Panel → Developer, then reboot. |
| `nvcc: command not found` | Check `/usr/local/cuda/bin` exists and re-run `source ~/.bashrc`. |
| Tunnel shows offline on `vscode.dev` | PC went to sleep, or WSL2 auto-stopped after closing the terminal. Check `code-cli tunnel status` inside Ubuntu. |
| `vscode.dev` blocked on work Wi-Fi | Corporate firewall blocking Microsoft tunnel domains — fall back to Google Colab / personal hotspot or use the home PC directly when home. |
