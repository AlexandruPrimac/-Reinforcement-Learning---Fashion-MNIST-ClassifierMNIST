# Reinforcement Learning Project - Moon Landing
## Team 1:
### - Alexandru Primac
### - Tanguy Geraedts


This project investigates how **reward shaping** and **algorithm selection** influence the performance of Deep Reinforcement Learning (DRL) agents. Using the `LunarLander-v3` environment, we compare the default gymnasium rewards against custom-engineered functions across multiple DRL architectures.

---

## Requirements

* **Python Version:** 3.10 (Recommended)
* **Environment:** LunarLander-v3 (Box2D)

### Installation
Install all dependencies using the provided requirements file:

```bash
pip install -r requirements.txt
```

## Project Structure
```
Data6-RL-MoonLanding/
│
├─ src/
│  ├─ train_baseline.py
│  ├─ train_custom_reward.py
│  ├─ train_custom_v2.py
│  ├─ train_custom_v3.py
│  ├─ train_extension.py
│  ├─ custom_env_wrapper.py
│  ├─ evaluate.py
│  ├─ visualize_results.py
│  └─ utils.py
│
├─ config/
│  ├─ config_baseline.yaml
│  ├─ config_custom.yaml
│  ├─ config_custom_v2.yaml
│  ├─ config_custom_v3.yaml
│  └─ config_extension.yaml
│
├─ logs/
├─ results/
└─ README.md
```

## Training the Agents

### 3.1 Baseline Training (Default Reward)

Trains a DQN agent using the default LunarLander-v3 reward.

```bash
python src/train_baseline.py
```

- Runs 3 independent trials (300k timesteps each)

- Saves TensorBoard logs to logs/baseline/

- Saves trained models to results/baseline/

## 3.2 Custom Reward Training (Main Version – v1)

Trains a DQN agent using the primary custom reward function.

```bash
python src/train_custom_reward.py
```

- Uses reward shaping focused on stability and smooth landings

- Logs stored in logs/custom/

- Models saved in results/custom/

## 3.3 Custom Reward Variants (v2 and v3)

To analyze the effect of reward shaping strength, two additional variants are provided.

Custom Reward v2 (lighter shaping):

```bash
python src/train_custom_v2.py
```


Custom Reward v3 (stability-focused shaping):

```bash
python src/train_custom_v3.py
```

Logs and models are stored in separate folders to keep experiments isolated.

## 3.4 Extension Experiment (Algorithm Comparison)

Trains a PPO agent using the same custom reward function (v1).

```bash
python src/train_extension.py
```

This experiment compares algorithm choice (DQN vs PPO) under identical reward conditions.

## 4. Evaluation

After training, evaluate all trained agents deterministically:

```bash
python src/evaluate.py
```

This script:

- Evaluates each trained model over multiple episodes

- Aggregates results across trials

Computes metrics such as:

- Mean reward

- Success rate

- Crash rate

Saves results as JSON files in the results/ directory

## 5. Visualizing Training Curves

To visualize training performance and compare experiments:

```bash
python src/visualize_results.py
```

This script:

- Reads TensorBoard logs

- Aggregates results across trials

Plots mean ± standard deviation training curves for:

- Baseline vs custom reward

- Custom reward vs extension

- Reward variants (v1, v2, v3)

## 6. Notes

Training is performed on CPU by default, which is sufficient for this environment.