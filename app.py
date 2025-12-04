import gradio as gr
import json
import ast
import os
import time
from datetime import datetime
from dotenv import load_dotenv
from agent.task_solve_agent import TaskSolveAgent
from gem_custom_env import ConvCustomEnv, NonConvCustomEnv

# Load environment variables
load_dotenv()

# Load data
ENV_DATA_PATH = "gem_custom_env/data/env_v1_85_brief.json"
TASK_DATA_PATH = "gem_custom_env/data/task_v2_gpt5_2550_w_checklist.json"

with open(ENV_DATA_PATH, "r", encoding="utf-8") as f:
    ENV_DATA = json.load(f)

with open(TASK_DATA_PATH, "r", encoding="utf-8") as f:
    TASK_DATA = json.load(f)

# Create env_id to env mapping
ENV_MAP = {env["env_id"]: env for env in ENV_DATA}

# Group tasks by env_id
TASKS_BY_ENV = {}
for task in TASK_DATA:
    env_id = task["env_id"]
    if env_id not in TASKS_BY_ENV:
        TASKS_BY_ENV[env_id] = []
    TASKS_BY_ENV[env_id].append(task)


def get_env_choices():
    """Get list of environment choices for dropdown"""
    choices = []
    for env in ENV_DATA:
        env_id = env["env_id"]
        env_name = env.get("env_class_name", f"Env_{env_id}")
        summary = env.get("environment_summary", "")
        choices.append(f"{env_id}: {env_name} - {summary}")
    return choices


def parse_env_choice(choice_str):
    """Parse env_id from choice string"""
    if not choice_str:
        return None
    return int(choice_str.split(":")[0])


def on_env_select(env_choice):
    """When environment is selected, display env info and update scenario choices"""
    env_id = parse_env_choice(env_choice)
    if env_id is None:
        # 重置环境相关展示与场景下拉
        return (
            "请选择左侧下拉中的一个环境以查看详情。",
            "尚未选择环境。",
            "尚未选择环境。",
            "尚未选择环境。",
            gr.update(choices=[], value=None, label="2️⃣ Select Scenario (请先选择环境)"),
            "",  # init_config_display
            ""   # task_display
        )

    env = ENV_MAP[env_id]
    
    # 1. Env Info
    env_info = f"""### Environment Information
**Env ID:** {env['env_id']}

**Name:** {env.get('env_class_name', 'N/A')}

**Summary:** {env.get('environment_summary', 'N/A')}

**Description:**
{env.get('environment_introduction', 'N/A')}

**Environment Rules:**
"""
    for rule in env.get('constraints_rules', []):
        env_info += f"- {rule}\n"
    
    # 2. State Schema
    state_schema = "### State Space Definition\n\n"
    for entity in env.get('state_space_definition', []):
        state_schema += f"**{entity.get('entity', 'Entity')}**\n"
        state_schema += f"- Attributes: {entity.get('attributes', 'N/A')}\n"
        state_schema += f"- Description: {entity.get('description', 'N/A')}\n\n"
    
    # 3. Tools Schema
    tools_schema = "### Available Tools\n\n"
    for tool in env.get('tools', []):
        func_info = tool['function']
        tools_schema += f"**{func_info.get('name', 'N/A')}**\n"
        tools_schema += f"- Description: {func_info.get('description', 'N/A')}\n"
        if 'parameters' in func_info:
            params = func_info['parameters']
            if 'properties' in params:
                tools_schema += "- Parameters:\n"
                for param_name, param_info in params['properties'].items():
                    param_type = param_info.get('type', 'any')
                    is_required = param_name in params.get('required', [])
                    required_mark = " (required)" if is_required else " (optional)"
                    tools_schema += f"  - `{param_name}` ({param_type}){required_mark}\n"
            else:
                tools_schema += f"- Parameters: `{json.dumps(params, ensure_ascii=False)}`\n"
        tools_schema += "\n"
    
    # 4. Program Implementation
    program_impl = f"```python\n{env.get('env_class_code', 'N/A')}\n```"
    
    # Update scenario choices
    tasks = TASKS_BY_ENV.get(env_id, [])
    scenario_choices = []
    for task in tasks:
        task_id = task.get('task_id', 'N/A')
        raw_text = task.get('task', '')
        preview = (raw_text[:80] + "...") if len(raw_text) > 80 else raw_text
        scenario_choices.append(f"{task_id}: {preview}")

    if not scenario_choices:
        scenario_label = "2️⃣ Select Scenario（该环境暂无可用任务）"
        default_scenario = None
        init_config_text = ""
        task_text = ""
    else:
        scenario_label = "2️⃣ Select Scenario"
        default_scenario = scenario_choices[0]  # 默认选择第一个
        
        # 获取第一个任务的详细信息
        init_config_text = f"### Initial Configuration\n\n```json\n{json.dumps(tasks[0].get('init_config', {}), indent=2, ensure_ascii=False)}\n```"
        task_text = f"### Task Description\n\n{tasks[0].get('task', 'N/A')}"

    return (
        env_info,
        state_schema,
        tools_schema,
        program_impl,
        gr.update(choices=scenario_choices, value=default_scenario, label=scenario_label),
        init_config_text,  # 初始配置
        task_text  # 任务描述
    )


def on_scenario_select(env_choice, scenario_choice):
    """When scenario is selected, display init_config and task"""
    env_id = parse_env_choice(env_choice)
    if env_id is None or not scenario_choice:
        return "", ""
    
    # Find the task
    task_id = scenario_choice.split(":")[0].strip()
    tasks = TASKS_BY_ENV.get(env_id, [])
    selected_task = None
    for task in tasks:
        if task.get('task_id') == task_id:
            selected_task = task
            break
    
    if not selected_task:
        return "Task not found", ""
    
    # Display init_config
    init_config_display = f"### Initial Configuration\n\n```json\n{json.dumps(selected_task.get('init_config', {}), indent=2, ensure_ascii=False)}\n```"
    
    # Display task
    task_display = f"### Task Description\n\n{selected_task.get('task', 'N/A')}"
    
    return init_config_display, task_display


def clear_all():
    """Clear all selections and reset to initial state"""
    return (
        None,  # env_dropdown
        "请选择左侧下拉中的一个环境以查看详情。",  # env_info_display
        "尚未选择环境。",  # state_schema_display
        "尚未选择环境。",  # tools_schema_display
        "尚未选择环境。",  # program_impl_display
        gr.update(choices=[], value=None),  # scenario_dropdown
        "",  # init_config_display
        "",  # task_display
        [],  # trajectory_output
        "Waiting for execution...",  # checkpoint_output
        "Waiting for execution...",  # reward_output
        gr.update(value=None, visible=False),  # download_file - hide when cleared
    )


def format_action_message(step_num, action):
    """Format action as a chat message content"""
    if not action:
        return ""
    
    tool_name = action.get('name', 'unknown')
    args = action.get('arguments', {})
    
    # Format arguments nicely
    args_str = ""
    if isinstance(args, dict):
        for k, v in args.items():
            # Truncate long values
            v_str = str(v)
            if len(v_str) > 200:
                v_str = v_str[:200] + "..."
            args_str += f"- **{k}**: {v_str}\n"
    else:
        args_str = str(args)
    
    timestamp = datetime.now().strftime("%H:%M:%S")
    msg = f"### Agent Action (Step {step_num} | {timestamp})\n\n"
    msg += f"**Tool:** `{tool_name}`\n\n"
    if args_str:
        msg += f"**Arguments:**\n{args_str}"
    
    return msg


def format_observation_message(step_num, observation):
    """Format observation as a chat message content with smart parsing"""
    if not observation:
        return ""
    
    # Extract observation type and content
    obs_type = 'unknown'
    if isinstance(observation, dict):
        obs_type = observation.get('type', 'unknown')
        obs_content = observation.get('content', str(observation))
    else:
        obs_content = str(observation)
    
    # timestamp = datetime.now().strftime("%H:%M:%S")
    msg = f"### Observation (Step {step_num})\n\n"
    
    # Add type badge
    if obs_type == 'tool':
        msg += "**Type:** 🔧 Tool Response\n\n"
    elif obs_type == 'user':
        msg += "**Type:** 👤 User Response\n\n"
    elif obs_type != 'unknown':
        msg += f"**Type:** {obs_type}\n\n"
    
    # Try to parse as JSON for better formatting
    try:
        import json
        if isinstance(obs_content, str) and obs_content.strip().startswith('{'):
            parsed = json.loads(obs_content)
            
            # Check if it's a success/error response
            if isinstance(parsed, dict):
                if 'success' in parsed:
                    status = "✅ Success" if parsed['success'] else "❌ Failed"
                    msg += f"**Status:** {status}\n\n"
                    
                    if parsed.get('success'):
                        if 'data' in parsed:
                            data = parsed['data']
                            if isinstance(data, dict):
                                msg += "**Data:**\n"
                                for k, v in data.items():
                                    v_str = json.dumps(v, ensure_ascii=False, indent=2) if isinstance(v, (dict, list)) else str(v)
                                    if len(v_str) > 300:
                                        v_str = v_str[:300] + "..."
                                    msg += f"- **{k}**: {v_str}\n"
                            elif isinstance(data, list):
                                msg += f"**Data:** {len(data)} items\n"
                                if len(data) > 0 and len(data) <= 3:
                                    msg += f"```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```\n"
                                elif len(data) > 3:
                                    msg += f"```json\n{json.dumps(data[:3], ensure_ascii=False, indent=2)}\n... ({len(data)-3} more items)\n```\n"
                            else:
                                msg += f"**Data:** {data}\n"
                        
                        if 'message' in parsed:
                            msg += f"\n**Message:** {parsed['message']}\n"
                    else:
                        if 'error' in parsed:
                            msg += f"**Error:** {parsed['error']}\n"
                        if 'message' in parsed:
                            msg += f"**Message:** {parsed['message']}\n"
                else:
                    # Generic JSON object
                    formatted_json = json.dumps(parsed, ensure_ascii=False, indent=2)
                    if len(formatted_json) > 1000:
                        formatted_json = formatted_json[:1000] + "\n... (truncated)"
                    msg += f"```json\n{formatted_json}\n```"
            else:
                # Not a dict, show as is
                formatted_json = json.dumps(parsed, ensure_ascii=False, indent=2)
                if len(formatted_json) > 1000:
                    formatted_json = formatted_json[:1000] + "\n... (truncated)"
                msg += f"```json\n{formatted_json}\n```"
        else:
            # Not JSON or user message
            if obs_type == 'user':
                # Special formatting for user conversation
                if '###STOP###' in obs_content:
                    msg += "🛑 **Conversation ended by user**\n\n"
                    obs_content = obs_content.replace('###STOP###', '').strip()
                
                if obs_content:
                    # Format user message as quote
                    msg += f"{obs_content}"
            else:
                # Plain text observation
                if len(obs_content) > 1000:
                    obs_content = obs_content[:1000] + "\n... (truncated)"
                msg += f"```\n{obs_content}\n```"
    except (json.JSONDecodeError, ValueError):
        # Failed to parse, show as plain text
        if obs_type == 'user':
            # User conversation message
            if '###STOP###' in obs_content:
                msg += "🛑 **Conversation ended by user**\n\n"
                obs_content = obs_content.replace('###STOP###', '').strip()
            
            if obs_content:
                msg += f"{obs_content}"
        else:
            if len(obs_content) > 1000:
                obs_content = obs_content[:1000] + "\n... (truncated)"
            msg += f"```\n{obs_content}\n```"
    
    return msg


def run_trajectory(env_choice, scenario_choice, env_mode, agent_model, agent_provider, 
                   shared_api_key, shared_base_url, user_model, user_provider, 
                   temperature, max_steps):
    """Run the agent on the selected environment and scenario with streaming updates"""
    
    # 固定使用 fc (Function Calling) 模式
    infer_mode = "fc"
    
    # Validate inputs
    env_id = parse_env_choice(env_choice)
    if env_id is None:
        yield [], "", "", gr.update(visible=False)
        return
    
    if not scenario_choice:
        yield [], "", "", gr.update(visible=False)
        return
    
    # Find the task
    task_id = scenario_choice.split(":")[0].strip()
    tasks = TASKS_BY_ENV.get(env_id, [])
    task_index = None
    for idx, task in enumerate(tasks):
        if task.get('task_id') == task_id:
            # Find index in original TASK_DATA
            for global_idx, global_task in enumerate(TASK_DATA):
                if global_task.get('task_id') == task_id and global_task.get('env_id') == env_id:
                    task_index = global_idx
                    break
            break
    
    if task_index is None:
        yield [], "", "", gr.update(visible=False)
        return
    
    # Set API keys temporarily（仅在用户显式填写时覆盖）
    original_keys = {}
    if shared_api_key:
        original_keys['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY')
        os.environ['OPENAI_API_KEY'] = shared_api_key
    if shared_base_url:
        original_keys['OPENAI_BASE_URL'] = os.environ.get('OPENAI_BASE_URL')
        os.environ['OPENAI_BASE_URL'] = shared_base_url
    
    history = []
    checkpoint_display = "### ⏳ Running...\n\nWaiting for trajectory to complete..."
    reward_display = "### ⏳ Running...\n\nWaiting for results..."
    
    yield history, checkpoint_display, reward_display, gr.update(visible=False)
    
    try:
        # progress(0.1, desc="Initializing environment...")
        
        env_config = {"mode": "train"}

        # 根据用户选择的环境模式（conversation/non_conversation）实例化对应的 Env 类
        if env_mode == "conversation":
            # 对话环境：需要用户模型配置
            env = ConvCustomEnv(
                mode=env_config["mode"],
                user_model=user_model,
                provider=user_provider,
                env_items_path=None,
                task_items_path=None,
            )
            agent_env_name = "custom_conversation"
        else:
            # 非对话环境：保持原有接口
            env = NonConvCustomEnv(**env_config)
            agent_env_name = "custom_non_conversation"
        
        # progress(0.2, desc="Creating agent...")
        
        # Create agent
        agent = TaskSolveAgent(
            env_name=agent_env_name,
            env=env,
            model=agent_model,
            provider=agent_provider,
            infer_mode=infer_mode,
            temperature=float(temperature),
            max_steps=int(max_steps),
            enable_thinking=False
        )
        
        # Reset agent
        agent.reset(task_index=task_index)
        
        # Show initial observation (Task)
        initial_obs = agent.current_observation
        if isinstance(initial_obs, dict):
            obs_content = initial_obs.get('content', str(initial_obs))
        else:
            obs_content = str(initial_obs)
            
        pending_obs_msg = f"### 📋 Initial Task\n\n{obs_content}"
        
        # Add initial task as user message
        history.append({"role": "user", "content": pending_obs_msg})
        yield history, checkpoint_display, reward_display, gr.update(visible=False)
        
        # Run agent step by step
        step_count = 0
        max_steps_int = int(max_steps)
        
        while (not agent.terminated) and (not agent.truncated) and (step_count < max_steps_int):
            # progress((0.3 + 0.6 * step_count / max_steps_int), desc=f"Step {step_count + 1}/{max_steps_int}...")
            
            # Execute one step
            observation, reward, terminated, truncated, info, action = agent.step()
            step_count += 1
            
            # Add action as assistant message
            action_msg = format_action_message(step_count, action)
            history.append({"role": "assistant", "content": action_msg})
            yield history, checkpoint_display, reward_display, gr.update(visible=False)
            
            # Add observation as user message
            obs_msg = format_observation_message(step_count, observation)
            history.append({"role": "user", "content": obs_msg})
            yield history, checkpoint_display, reward_display, gr.update(visible=False)
        
        # progress(0.95, desc="Calculating rewards...")
        
        # Now calculate checkpoint results
        checkpoint_display = "### ✅ Checkpoint Results\n\n"
        task_item = TASK_DATA[task_index]
        checklist = task_item.get('checklist_with_func', [])
        
        # Get states from environment trajectory (not agent trajectory)
        init_state = None
        final_state = None
        
        if hasattr(env, 'init_state') and hasattr(env, 'pred_final_state'):
            init_state = env.init_state
            final_state = env.pred_final_state
        elif hasattr(env, 'trajectory') and len(env.trajectory) > 0:
            # Fallback: get from env trajectory
            if 'state_snapshot' in env.trajectory[0]:
                init_state = env.trajectory[0]['state_snapshot']
            if 'state_snapshot' in env.trajectory[-1]:
                final_state = env.trajectory[-1]['state_snapshot']
        
        # Calculate rewards for each checkpoint
        from gem_custom_env.utils.env_util import run_check_function
        
        total_score = 0.0
        passed = 0
        
        # Create table header
        checkpoint_display += "| # | Checkpoint Description | Status | Score |\n"
        checkpoint_display += "|---|------------------------|--------|-------|\n"
        
        for idx, check_item in enumerate(checklist):
            check_desc = check_item.get('check_item', f'Checkpoint {idx+1}')
            check_func = check_item.get('check_func', '')
            
            # Try to evaluate
            if check_func and init_state and final_state:
                success, score, error = run_check_function(check_func, init_state, final_state)
                if success and score is not None:
                    status = "✅ Pass" if score > 0.5 else "❌ Fail"
                    checkpoint_display += f"| {idx+1} | {check_desc} | {status} | {score:.2f} |\n"
                    total_score += score
                    if score > 0.5:
                        passed += 1
                else:
                    checkpoint_display += f"| {idx+1} | {check_desc} | ⚠️ Error | - |\n"
            else:
                checkpoint_display += f"| {idx+1} | {check_desc} | ⏳ Not evaluated | - |\n"
        
        # Reward info - formatted as table
        reward_display = "### 🏆 Reward Information\n\n"
        reward_display += "| Metric | Value |\n"
        reward_display += "|--------|-------|\n"
        reward_display += f"| Total Steps | {agent.step_count} |\n"
        reward_display += f"| Terminated | {'✅ Yes' if agent.terminated else '❌ No'} |\n"
        reward_display += f"| Truncated | {'⚠️ Yes' if agent.truncated else '✅ No'} |\n"
        
        # Use the reward from agent (which comes from env)
        if len(checklist) > 0 and total_score > 0:
            avg_score = total_score / len(checklist)
            reward_display += f"| Checkpoints Passed | {passed}/{len(checklist)} |\n"
            reward_display += f"| Average Checkpoint Score | {avg_score:.4f} |\n"
        
        # Show agent's total reward (accumulated from env)
        reward_display += f"| Final Reward (from environment) | {agent.total_reward:.4f} |\n"
        
        # progress(1.0, desc="Complete!")
        
        # Collect full result data (matching task_solve_agent.py's run() return structure)
        result_data = {
            "task_info": agent.task_info,
            "tools": agent.tools,
            "user_tools": agent.user_tools,
            "messages": agent.messages,
            "user_messages": agent.user_messages,
            "trajectory": agent.trajectory,
            "total_reward": agent.total_reward,
            "terminated": agent.terminated,
            "truncated": agent.truncated,
            "final_observation": agent.current_observation,
            "final_info": agent.current_info,
            "steps": agent.step_count,
        }
        
        # Save to file
        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        if env_mode == "conversation":
            filename = f"{agent_env_name}-{agent_model}-{infer_mode}_{user_model}_{timestamp}.json"
        else:
            filename = f"{agent_env_name}-{agent_model}-{infer_mode}_{timestamp}.json"
        
        save_dir = "result_gradio"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=4, ensure_ascii=False)
        
        # Final yield with all completed info and file path for download
        yield history, checkpoint_display, reward_display, gr.update(value=save_path, visible=True)
        
    except Exception:
        import traceback
        error_msg = f"### ❌ Error\n\n```\n{traceback.format_exc()}\n```"
        history.append({"role": "assistant", "content": error_msg})
        yield history, "### ❌ Error\nExecution failed", "### ❌ Error\nExecution failed", gr.update(visible=False)
    
    finally:
        # Restore original API keys
        for key, value in original_keys.items():
            if value is not None:
                os.environ[key] = value
            elif key in os.environ:
                del os.environ[key]


# Build Gradio interface
with gr.Blocks(title=" Agent Synthetic Environment Test Platform") as demo:
    gr.Markdown("# Agent Synthetic Environment Test Platform")
    gr.Markdown("Test and visualize AI agents in synthetic environments with custom scenarios")
    
    with gr.Row():
        # Left Column: Environment and Scenario Selection
        with gr.Column(scale=1):
            gr.Markdown("## Environment & Scenario")
            
            # 1. Select Environment
            env_dropdown = gr.Dropdown(
                choices=get_env_choices(),
                label="1️⃣ Select Environment",
                interactive=True,
                allow_custom_value=False,
                filterable=False,
                value=None
            )
            
            # Environment Info (collapsible)
            with gr.Accordion("Environment Information", open=False):
                env_info_display = gr.Markdown("Select an environment to view details")
            
            with gr.Accordion("State Schema", open=False):
                state_schema_display = gr.Markdown("Select an environment to view state schema")
            
            with gr.Accordion("Tools Schema", open=False):
                tools_schema_display = gr.Markdown("Select an environment to view tools")
            
            with gr.Accordion("Program Implementation", open=False):
                program_impl_display = gr.Markdown("Select an environment to view implementation")
            
            # 2. Select Scenario
            gr.Markdown("---")
            scenario_dropdown = gr.Dropdown(
                label="2️⃣ Select Scenario",
                interactive=True,
                allow_custom_value=False,
                filterable=False
            )
            
            with gr.Accordion("Initial Configuration", open=False):
                init_config_display = gr.Markdown("Select a scenario to view configuration")
            
            with gr.Accordion("Task Description", open=True):
                task_display = gr.Markdown("Select a scenario to view task")
        
        # Middle Column: Execution Results
        with gr.Column(scale=3):
            gr.Markdown("## Execution")
            
            # Control buttons
            with gr.Row():
                run_btn = gr.Button("▶️ Start Trajectory", variant="primary", size="lg")
                clear_btn = gr.Button("🔄 Clear All", variant="secondary", size="lg")

            # Trajectory display (using Chatbot for scrollable conversation)
            # with gr.Accordion("💬 Conversation", open=True):
            trajectory_output = gr.Chatbot(
                label="Trajectory",
                height=600,
                show_label=False
            )

            gr.Markdown("---")
            download_file = gr.DownloadButton(label="Result JSON Download", visible=False)

            # with gr.Accordion("Checkpoint Details", open=True):
            gr.Markdown("## Evaluation Checkpoints")
            checkpoint_output = gr.Markdown("Waiting for execution...")
                
        # Right Column: Execution Control & Model Configuration
        with gr.Column(scale=1):
            gr.Markdown("## Config")
            
            # Environment mode selection
            env_mode = gr.Radio(
                choices=["conversation", "non_conversation"],
                value="conversation",
                label="Environment Mode",
                # info="non_conversation: 直接工具调用 | conversation: 与模拟用户对话"
            )

            shared_api_key = gr.Textbox(
                label="Shared API Key",
                type="password",
                value="",
                placeholder="Leave empty to use .env file"
            )
            shared_base_url = gr.Textbox(
                label="Shared Base URL",
                placeholder="e.g., https://api.openai.com/v1"
            )
            
            # Inference mode 固定为 fc，不再需要 gr.Radio 组件
            infer_mode = "fc"  # 固定为 Function Calling 模式
            
            max_steps = gr.Slider(
                minimum=1,
                maximum=100,
                value=30,
                step=1,
                label="Max Steps"
            )

            # Control buttons
            # with gr.Row():
            #     run_btn = gr.Button("▶️ Start Trajectory", variant="primary", size="lg")
            #     clear_btn = gr.Button("🔄 Clear All", variant="secondary", size="lg")
            
            # gr.Markdown("---")
            
            # Configuration Group
            # Agent Model Settings (可折叠)
            with gr.Accordion("Agent Model", open=False):
                with gr.Row():
                    agent_model = gr.Textbox(
                        label="Model Name",
                        value="gpt-4o-mini",
                        # placeholder="e.g., gpt-4o-mini, gpt-4"
                    )
                    agent_provider = gr.Textbox(
                        label="Provider",
                        value="openai",
                        # placeholder="e.g., openai, anthropic"
                    )

            # User Model Settings (for conversation mode，可折叠)
            with gr.Accordion("User Model", open=False, visible=True) as user_model_section:
                with gr.Row():
                    user_model = gr.Textbox(
                        label="Model Name",
                        value="gpt-4o-mini",
                        # placeholder="e.g., gpt-4o-mini"
                    )
                    user_provider = gr.Textbox(
                        label="Provider",
                        value="openai",
                        # placeholder="e.g., openai"
                    )

            temperature = gr.Slider(
                minimum=0.0,
                maximum=2.0,
                value=0.5,
                step=0.1,
                label="Temperature"
            )

            
            gr.Markdown("## Evaluation Results")
            
            reward_output = gr.Markdown("Waiting for execution...")
            

            

    
    # Function to toggle user model section
    def toggle_user_model(mode):
        # print(f"Toggling user model section, mode={mode}")
        return gr.update(visible=(mode == "conversation"))
    
    # Event handlers
    env_dropdown.change(
        fn=on_env_select,
        inputs=[env_dropdown],
        outputs=[env_info_display, state_schema_display, tools_schema_display, 
                program_impl_display, scenario_dropdown,
                init_config_display, task_display]
    )
    
    scenario_dropdown.change(
        fn=on_scenario_select,
        inputs=[env_dropdown, scenario_dropdown],
        outputs=[init_config_display, task_display]
    )
    
    env_mode.change(
        fn=toggle_user_model,
        inputs=[env_mode],
        outputs=[user_model_section]
    )
    
    run_btn.click(
        fn=run_trajectory,
        inputs=[env_dropdown, scenario_dropdown, env_mode, agent_model, agent_provider,
               shared_api_key, shared_base_url, user_model, user_provider,
               temperature, max_steps],
        outputs=[trajectory_output, checkpoint_output, reward_output, download_file]
    )
    
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[env_dropdown, env_info_display, state_schema_display, tools_schema_display,
                program_impl_display, scenario_dropdown, init_config_display, task_display,
                trajectory_output, checkpoint_output, reward_output, download_file]
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
