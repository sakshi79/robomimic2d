"""RoboMimic2D environments. Importing this package registers all envs with Gymnasium."""
import gymnasium as gym

gym.register(id="Lift2D", entry_point="robomimic2d.lift2d.env:Lift2DEnv")
gym.register(id="Stack2D", entry_point="robomimic2d.stack2d.env:Stack2DEnv")