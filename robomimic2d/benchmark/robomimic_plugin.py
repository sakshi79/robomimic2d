"""Make robomimic create RoboMimic2D environments.

robomimic picks the environment class for a dataset or checkpoint in `robomimic.utils.env_utils.get_env_class`,
which only knows robosuite, gym and iGibson. `register()` adds a fourth env type, ENVS2D_TYPE, for our tasks,
so robomimic's own tools work with RoboMimic2D: training-time rollouts, run_trained_agent, playback_dataset
and dataset_states_to_obs. robomimic2d-convert marks datasets with this type.

Use the `robomimic2d-train`, `robomimic2d-run-agent`, `robomimic2d-playback` and `robomimic2d-states-to-obs` commands, which call
`register()` and then run robomimic's own script with the same arguments.
"""
import runpy
import sys

ENVS2D_TYPE = 4


def register():
    """Teach robomimic's env factory about RoboMimic2D. Safe to call more than once."""
    import robomimic.envs.env_base as EB
    import robomimic.utils.env_utils as EnvUtils
    import robomimic2d  # noqa: F401  (registers the envs with Gymnasium)

    if getattr(EnvUtils, "_robomimic2d_registered", False):
        return
    EB.EnvType.ENVS2D_TYPE = ENVS2D_TYPE
    original_class = EnvUtils.get_env_class

    def get_env_class(env_meta=None, env_type=None, env=None):
        if EnvUtils.get_env_type(env_meta=env_meta, env_type=env_type, env=env) == ENVS2D_TYPE:
            from robomimic2d.envs.env_gym import EnvGym2D
            return EnvGym2D
        return original_class(env_meta=env_meta, env_type=env_type, env=env)

    # env_utils looks get_env_class up by name at call time, so replacing it here reaches every robomimic tool
    EnvUtils.get_env_class = get_env_class
    EnvUtils._robomimic2d_registered = True


def run_robomimic_script(name):
    """Run `python -m robomimic.scripts.<name>` with this process's arguments, after register()."""
    register()
    sys.argv[0] = f"robomimic.scripts.{name}"
    runpy.run_module(f"robomimic.scripts.{name}", run_name="__main__", alter_sys=True)


def train():
    run_robomimic_script("train")


def run_trained_agent():
    run_robomimic_script("run_trained_agent")


def playback_dataset():
    # playback_dataset looks up a default camera per env type, and has none for ours; our renderer has one view,
    # so any camera name works
    if "--render_image_names" not in sys.argv:
        sys.argv += ["--render_image_names", "agentview"]
    run_robomimic_script("playback_dataset")


def dataset_states_to_obs():
    run_robomimic_script("dataset_states_to_obs")
