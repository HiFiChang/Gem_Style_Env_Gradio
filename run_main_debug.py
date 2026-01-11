import sys
sys.path.append('/mnt/ssd2/xuanwu/GemStyleEnv/gem_style_env_demo')

import os
import json
import time
from tqdm import tqdm
from copy import deepcopy
from dotenv import load_dotenv

from agent.task_solve_agent import TaskSolveAgent

# gem_custom_env
from gem_custom_env import ConvCustomEnv, NonConvCustomEnv
# gem_taubench_env
from gem_taubench_env import TauBenchRetailEnv, TauBenchAirlineEnv
# gem_tau2bench_env
from gem_tau2bench_env import Tau2TelecomEnv
# BFCL
from gem_bfcl_env import BfclEnv


env_cls_map = {
    "custom_conversation": ConvCustomEnv,
    "custom_non_conversation": NonConvCustomEnv,
    "tau_bench_retail": TauBenchRetailEnv,
    "tau_bench_airline": TauBenchAirlineEnv,
    "tau2_telecom": Tau2TelecomEnv,
    "bfcl": BfclEnv
}

max_steps_map = {
    "custom_conversation": 40,
    "custom_non_conversation": 30,
    "tau_bench_retail": 30,
    "tau_bench_airline": 30,
    "tau2_telecom": 100,
    "bfcl": 40
}

def get_current_time():
    return time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def solve_task(env_name, env_config, agent_model, agent_model_provider, infer_mode, enable_thinking, task_id):
    # Environment configuration
    try:
        env = env_cls_map[env_name](**env_config)
    except Exception as e:
        raise Exception(f"Error in env_cls_map[{env_name}](**env_config): {repr(e)}")
    
    # Solve agent configuration
    agent = TaskSolveAgent(
        env_name=env_name,
        env=env,
        model = agent_model,
        provider = agent_model_provider,
        infer_mode=infer_mode,
        temperature=0.5,
        max_steps=30,
        enable_thinking=enable_thinking
    )
    
    # Execute
    save_data = {}
    result = agent.run(task_index=task_id)
    save_data.update(result)
    return save_data




if __name__ == "__main__":
    # Load environment variables
    load_dotenv()
    # Settings
    agent_model = "gpt-4.1"
    agent_model_provider = "openai"
    
    # infer_mode = "prompt"
    infer_mode = "fc"
    
    # Only useful for models like Qwen3-8B that support thinking toggle, not for GPT-4
    enable_thinking = False
    # enable_thinking = True

    
    # Custom non-conversation
    # task_id 0-2249
    # env_name = "custom_non_conversation"
    # env_config = {"mode": "train"}
    # task_id = 0
    
    # # Custom conversation
    # # task_id 0-2249
    # env_name = "custom_conversation"
    # env_config = {
    #     "mode": "train", 
    #     "user_model": "gpt-41-0414-global", 
    #     "provider": "openai",
    # }
    # task_id = 0
    
    # # tau bench retail
    # # task_id 0-115
    # env_name = "tau_bench_retail"
    # env_config = {
    #     "mode": "eval", 
    #     "user_model" : "gpt-41-0414-global",
    #     # "user_strategy": "llm",
    #     "user_strategy": "llm_react",
    #     "user_provider": "openai",
    # }
    # task_id = 0
    
    # # tau bench airline
    # # task_id 0-49
    # env_name = "tau_bench_airline"
    # env_config = {
    #     "mode": "eval", 
    #     "user_model" : "gpt-41-0414-global",
    #     "user_strategy": "llm",
    #     # "user_strategy": "llm_react",
    #     "user_provider": "openai",
    # }
    # task_id = 0
    
    # tau2 telecom
    env_name = "tau2_telecom"
    env_config = {
        "mode": "eval",
        "user_model": "gpt-4.1",
        "user_provider": "openai",
        "max_steps": 100,
        "max_errors": 10,
        "policy_type": "manual",  # "manual" or "workflow"
    }
    task_id = 0 
    
    # BFCL
    # task_id multi_turn_base_0-multi_turn_base_199
    # Note: BFCL code currently only supports prompt mode
    # env_name = "bfcl"
    # assert infer_mode == "prompt"
    # env_config = {"mode": "multi_turn_base"}
    # task_id = "multi_turn_base_0" 
    
    if env_name in ["bfcl", "custom_non_conversation"]:
        save_file_path = f"result_debug/{env_name}-{agent_model}-{infer_mode}_{get_current_time()}.json"
    elif env_name in ["custom_conversation"]:
        save_file_path = f"result_debug/{env_name}-{agent_model}-{infer_mode}_{env_config['user_model']}_{get_current_time()}.json"
    elif env_name == "tau2_telecom":
        save_file_path = f"result_debug/{env_name}-{agent_model}-{infer_mode}_{env_config['user_model']}_{env_config.get('policy_type', 'manual')}_{get_current_time()}.json"
    else: # tau bench retail/airline
        save_file_path = f"result_debug/{env_name}-{agent_model}-{infer_mode}_{env_config['user_model']}_{env_config['user_strategy']}_{get_current_time()}.json"
    
    # run
    result = solve_task(
        env_name = env_name,
        env_config = env_config,
        agent_model = agent_model,
        agent_model_provider = agent_model_provider,
        infer_mode = infer_mode,
        enable_thinking = enable_thinking,
        task_id = task_id
    )
    print("save_file_path:", save_file_path)
    if not os.path.exists(os.path.dirname(save_file_path)):
        os.makedirs(os.path.dirname(save_file_path))
    save_json(save_file_path, result)