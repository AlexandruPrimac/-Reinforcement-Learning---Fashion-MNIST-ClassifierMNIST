import gymnasium as gym


class CustomRewardWrapper(gym.Wrapper):
    """
       Custom reward wrapper for the LunarLander environment.

       This wrapper augments the default environment reward with additional
       shaping terms to encourage more stable, efficient, and precise landings.
       The environment dynamics and transitions remain unchanged; only the
       reward signal is modified.

       The custom reward is designed to:
         - Penalize unstable behavior (large tilt and angular velocity)
         - Discourage hovering by applying a small per-step penalty
         - Encourage centered descent toward the landing pad
         - Strongly reward successful landings
         - Penalize crashes

       All reward components are controlled via a YAML configuration file.
       Setting a weight to zero disables the corresponding shaping term, allowing
       easy experimentation without changing code.
       """
    def __init__(self, env: gym.Env, cfg: dict):
        super().__init__(env)
        # Get the weights dictionary from the config
        w = cfg.get("reward_weights", {})

        # Mapping YAML keys to Python variables with safe defaults
        self.angle_weight = w.get("angle_weight", 0.0)
        self.stability_bonus = w.get("stability_bonus", 0.0)  # Used for ang_vel
        self.center_bonus = w.get("center_bonus", 0.0)
        self.landing_bonus = w.get("landing_bonus", 0.0)
        self.fuel_penalty_weight = w.get("fuel_penalty", 0.0)
        self.crash_penalty = w.get("crash_penalty", 0.0)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x, y, vx, vy, angle, ang_vel, left_leg, right_leg = obs

        shaped_reward = reward

        # 1. Angle & Stability (Postural Penalties)
        # We use the weights directly. If they are 0 in YAML, this does nothing.
        shaped_reward -= abs(angle) * (self.angle_weight * 0.1)
        shaped_reward -= abs(ang_vel) * (self.stability_bonus * 0.1)

        # 2. Time/Step Penalty
        # If fuel_penalty is provided in YAML, use it as a step penalty
        if self.fuel_penalty_weight != 0:
            shaped_reward -= abs(self.fuel_penalty_weight)
        else:
            # Default small penalty to prevent hovering if no fuel penalty is set
            shaped_reward -= 0.1

            # 3. Conditional Center Bonus (Only if descending)
        if vy < 0 and abs(x) < 0.1:
            shaped_reward += (self.center_bonus * 0.05)

        # 4. Landing & Crash Logic
        # If the agent crashes (terminated and negative reward)
        if terminated and reward < -50:
            shaped_reward += self.crash_penalty  # Adding a negative value

        # If the agent lands (terminated and positive reward)
        if terminated and reward > 50:
            shaped_reward += self.landing_bonus

        return obs, shaped_reward, terminated, truncated, info