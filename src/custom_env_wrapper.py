import gymnasium as gym


class CustomRewardWrapper(gym.Wrapper):
    """
    Custom reward wrapper for LunarLander-v3 based on observation-based shaping.
    """

    def __init__(self, env: gym.Env, cfg: dict):
        super().__init__(env)
        w = cfg.get("reward_weights", {})

        self.angle_weight = w.get("angle_weight", 2.0)
        self.angular_vel_weight = w.get("stability_bonus", 0.5)
        self.center_bonus = w.get("center_bonus", 5.0)
        self.landing_bonus = w.get("landing_bonus", 10.0)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Unpack observation
        x, y, vx, vy, angle, ang_vel, left_leg, right_leg = obs

        shaped_reward = reward

        # Penalize tilt
        shaped_reward += -abs(angle) * self.angle_weight

        # Penalize spinning
        shaped_reward += -abs(ang_vel) * self.angular_vel_weight

        # Bonus for being centered
        if abs(x) < 0.1:
            shaped_reward += self.center_bonus

        # Bonus for stable landing
        if left_leg and right_leg and abs(angle) < 0.1:
            shaped_reward += self.landing_bonus

        return obs, shaped_reward, terminated, truncated, info
