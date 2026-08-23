# python


## install uv and its dependencies

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```


```bash
# Create a new virtual environment with Python 3.10 (recommended for MuJoCo)
uv venv --python 3.10

# Activate the environment
# On Linux/macOS:
source .venv/bin/activate
```

```bash
uv pip install mujoco "gymnasium[mujoco]" "stable-baselines3[extra]" tensorboard
```


## Scripts

```bash
cd python/ant
```
```bash
python train.py
```

```bash
tensorboard --logdir=logs
```

```bash
firefox http://localhost:6006/
```


```bash
python demo.py
```

## References
https://www.reinforcementlearningpath.com/how-to-setup-mujoco-gymnasium-pytorch-sb3-and-tensorboard-on-windows 


