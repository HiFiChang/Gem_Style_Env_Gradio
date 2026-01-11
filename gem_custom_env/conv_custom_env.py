# conv_custom_env.py
from gem_custom_env.utils.user_agent import UserAgent, user_system_prompt_v2
from .base_custom_env import BaseCustomEnv

class ConvCustomEnv(BaseCustomEnv):
    def __init__(self, mode, user_model, provider, env_items_path=None, task_items_path=None, api_key=None, base_url=None):
        self.user_agent = UserAgent(
            system_prompt=user_system_prompt_v2,
            model=user_model,
            provider=provider,
            api_key=api_key,
            base_url=base_url,
        )
        super().__init__(mode=mode, env_items_path=env_items_path, task_items_path=task_items_path)

    def get_initial_observation(self, task_item: dict):
        return self.user_agent.get_init_reply(task=task_item['task'])

    def is_action_terminated(self, action: dict):
        return False  # Conversation mode doesn't depend on action termination

    def is_observation_terminated(self, action: dict, observation: str):
        return action.get("name") == "chat_with_user" and "###STOP###" in str(observation)
