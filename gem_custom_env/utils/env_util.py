import json
import types
from copy import deepcopy

def init_env_class(env_class_code: str, env_class_name: str):
    """
    从源码字符串初始化环境类。
    
    :param env_class_code: 环境类的 Python 源码字符串
    :param env_class_name: 环境类的名称（必须在源码中定义）
    :return: 环境类对象
    """
    module = types.ModuleType("dynamic_env")
    exec(env_class_code, module.__dict__)
    
    if not hasattr(module, env_class_name):
        raise ValueError(f"Class '{env_class_name}' not found in provided env_class_code.")
    
    return getattr(module, env_class_name)


def init_env_instance(env_class, init_config=None):
    """
    从环境类创建环境实例，并应用初始配置。
    
    :param env_class: 环境类对象
    :param init_config: dict，可选，初始属性配置
    :return: 环境实例对象
    """
    init_config = deepcopy(init_config)
    try:
        # 如果构造函数支持传入 dict
        if init_config and isinstance(init_config, dict):
            env_instance = env_class(init_config)
        else:
            env_instance = env_class({})
    except TypeError:
        # 构造函数无参数情况
        env_instance = env_class()
    
    if init_config:
        for key, value in init_config.items():
            setattr(env_instance, key, value)
    
    return env_instance



def get_state_diff(old_state: dict, new_state: dict, ignore_keys: list = []) -> dict:
    """
    Compare changes between two state dictionaries, output change details:
    - Added keys
    - Removed keys
    - Changed values
    
    For dict type values, recursively compare internal changes.
    """
    old_state = deepcopy(old_state)
    new_state = deepcopy(new_state)
    diff_result = {}

    # Find union of all keys
    all_keys = set(old_state.keys()) | set(new_state.keys())

    for key in all_keys:
        old_val = old_state.get(key)
        new_val = new_state.get(key)

        if key not in old_state: # Added key
            diff_result[key] = {"added": new_val}
        elif key not in new_state: # Removed key
            diff_result[key] = {"removed": old_val}
        else: # Both exist → compare values
            if isinstance(old_val, dict) and isinstance(new_val, dict):
                # Recursively compare dict
                sub_diff = get_state_diff(old_val, new_val)
                if sub_diff:  # Only record if there are changes
                    diff_result[key] = sub_diff
            else:
                # Simple type comparison
                if old_val != new_val:
                    diff_result[key] = {"changed": {"old":old_val, "new":new_val}}
                    
    # Ignore specified keys
    for key in ignore_keys:
        if key in diff_result:
            del diff_result[key]

    return deepcopy(diff_result)


def get_state_info(env_instance):
    """Return environment instance's state dictionary (excluding built-in attributes)"""
    return deepcopy({
        k: v for k, v in vars(env_instance).items()
        if not (k.startswith("__") and k.endswith("__"))
    })


# def exec_check_func(check_func, state_diff) -> bool:
#     """Execute check_func"""
#     state_diff = deepcopy(state_diff)
#     namespace = {}
#     exec(check_func, namespace)
#     try:
#         result = namespace["check_state"](state_diff)
#     except Exception as e:
#         import traceback
#         print("Function execution failed:", e)
#         # print("Traceback:\n", traceback.format_exc())
#         return False
#     return result

def run_check_function(func_code: str, init_state: dict, final_state: dict):
    """
    Dynamically execute a verification function defined in func_code.
    """
    safe_globals = {
        '__builtins__': __builtins__,
    }
    safe_globals.update({"initial_state": deepcopy(init_state)})

    try:
        # Execute in safe_globals, function will retain this global scope
        exec(func_code, safe_globals)

        if 'check_func' not in safe_globals:
            return False, None, "Function 'check_func' not found."

        result = safe_globals['check_func'](final_state)

        if not isinstance(result, bool):
            print("Function did not return a boolean. Result: {result}")
            return False, None, "Function did not return a boolean."

        return True, result, None
    except Exception as e:
        print("Error:", e)
        return False, None, str(e)