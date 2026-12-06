"""XPolicyLab policy that forwards RoboDojo's eval observations to the rdskills server (tools/server.py) and returns its joint targets.

Copied to <RoboDojo overlay>/XPolicyLab/policy/RdSkill. It runs in XPolicyLab's small venv (no torch); the skills run in another process.
The same forwarder, server and inference procedure for every task: nothing here or in the server looks at the task name.
"""

from multiprocessing.connection import Client

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.policy.RdSkill.wire import pack, unpack


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        self.conn = Client(("127.0.0.1", int(model_cfg["rd_port"])), authkey=b"rdskills")

    def _call(self, *msg):
        self.conn.send(pack(list(msg)))
        return unpack(self.conn.recv())

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._call("update", obs_list)

    def get_action(self):
        return self.get_action_batch()[0]

    def get_action_batch(self, env_idx_list=None):
        return self._call("act", env_idx_list)

    def reset(self):
        self._call("reset")
