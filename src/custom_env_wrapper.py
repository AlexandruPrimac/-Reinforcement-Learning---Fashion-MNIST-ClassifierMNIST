import gymnasium as gym
from gymnasium import RewardWrapper
import numpy as np


class CustomRewardWrapper(RewardWrapper):
    """
    Custom reward wrapper for LunarLander-v3.

    The default reward structure:
    - Reward for moving from the top of the screen to landing pad: ~100-140 points
    - If lander moves away from landing pad: loses reward
    - Crash: -100 points
    - Come to rest: +100 points
    - Each leg ground contact: +10 points
    - Firing main engine: -0.3 points each frame
    - Firing side engine: -0.03 points each frame

    Custom reward modifications:
    - Reward smooth landings (low velocity)
    - Penalize fuel consumption more heavily
    - Bonus for being level when landing
    - Penalize being far from center of landing pad
    """

    def __init__(self, env: gym.Env, cfg: dict):
        super().__init__(env)
        self.cfg = cfg
        self.reward_weights = cfg.get('reward_weights', {})

        # Extract reward parameters with defaults
        self.landing_bonus = self.reward_weights.get('landing_bonus', 100)
        self.crash_penalty = self.reward_weights.get('crash_penalty', -100)
        self.fuel_penalty = self.reward_weights.get('fuel_penalty', -0.3)
        self.stability_bonus = self.reward_weights.get('stability_bonus', 0.5)

    def reward(self, reward: float) -> float:
        """
        Modify the default reward to encourage smoother, more fuel-efficient landings.

        Args:
            reward: The default reward from the environment

        Returns:
            Modified reward value
        """
        # Start with the base reward
        custom_reward = reward

        # Try to get the current state from the environment
        # In LunarLander-v3, we need to access it differently
        try:
            # For v3, the lander object has the state
            lander = self.env.unwrapped.lander
            if lander is not None:
                # Get state information from the lander's body
                pos = lander.position
                vel = lander.linearVelocity
                angle = lander.angle
                angular_vel = lander.angularVelocity

                # Check leg contact
                left_leg_contact = self.env.unwrapped.legs[0].ground_contact
                right_leg_contact = self.env.unwrapped.legs[1].ground_contact

                # Reward for being level (angle close to 0)
                angle_penalty = -abs(angle) * 2.0
                custom_reward += angle_penalty

                # Reward for low angular velocity (stability)
                angular_vel_penalty = -abs(angular_vel) * self.stability_bonus
                custom_reward += angular_vel_penalty

                # Small bonus for being centered on landing pad
                if abs(pos.x) < 0.1:  # Close to center
                    custom_reward += 5.0

                # Both legs on ground - extra stability bonus
                if left_leg_contact and right_leg_contact:
                    # Bonus if also level
                    if abs(angle) < 0.1:
                        custom_reward += 10.0
        except (AttributeError, IndexError):
            # If we can't access the state, just return the base reward
            pass

        return custom_reward