from flask import Flask, request, jsonify
from flask_cors import CORS
from task_manager import TaskManager
from rl_agent import QLearningAgent
from environment import DailyPlannerEnv
import os
import copy
from datetime import datetime
import numpy as np
import sys

sys.stdout.reconfigure(encoding='utf-8')

app = Flask(__name__)
CORS(app)

task_manager = TaskManager(file_path="backend/tasks.json")
agent = QLearningAgent()

if agent.load_model("backend/q_table.npy"):
    print("🧠 Q-model: loaded from q_table.npy")
else:
    print("🧠 Q-model: starting fresh")

print("✅ RL Task Planner Backend running at http://localhost:5000")
print("📂 Tasks saved to: backend/tasks.json")
print("🌐 Open frontend/index.html in your browser to use the app")

@app.route('/api/tasks', methods=['GET', 'POST'])
def handle_tasks():
    if request.method == 'POST':
        data = request.json
        task = task_manager.add_task(
            name=data.get('name'),
            priority=int(data.get('priority', 1)),
            duration=int(data.get('duration', 1)),
            deadline=data.get('deadline'),
            category=data.get('category', 'work')
        )
        return jsonify(task)
    elif request.method == 'GET':
        all_tasks = task_manager.get_all_tasks()
        pending = task_manager.get_pending_tasks()
        completed = [t for t in all_tasks if t['status'] == 'completed']
        missed = [t for t in all_tasks if t['status'] == 'missed']
        return jsonify({
            "all": all_tasks,
            "pending": pending,
            "stats": {
                "completed": len(completed),
                "missed": len(missed),
                "pending": len(pending)
            }
        })

@app.route('/api/tasks/<task_id>', methods=['DELETE'])
def delete_task(task_id):
    task_manager.delete_task(task_id)
    return jsonify({"success": True})

@app.route('/api/tasks/<task_id>/complete', methods=['POST'])
def complete_task(task_id):
    task = task_manager.complete_task(task_id)
    return jsonify(task)

def sort_tasks(tasks):
    def sort_key(t):
        prio = -int(t.get('priority', 1))
        dl = t.get('deadline')
        dl_val = dl if dl else "99:99"
        return (prio, dl_val)
    return sorted(tasks, key=sort_key)

@app.route('/api/train', methods=['POST'])
def train():
    data = request.json or {}
    episodes = int(data.get('episodes') or 100)
    start_time = int(data.get('start_time') or 9)
    end_time = int(data.get('end_time') or 17)
    decay_rate_raw = data.get('decay_rate')
    decay_rate = float(decay_rate_raw) if decay_rate_raw is not None else 0.995
    agent.epsilon_decay = decay_rate
    
    if data.get('reset_epsilon'):
        agent.epsilon = 1.0
        
    rewards = []
    epsilons = []
    
    for ep in range(episodes):
        env_tasks = sort_tasks(copy.deepcopy(task_manager.get_pending_tasks()))
        env = DailyPlannerEnv(tasks=env_tasks, free_slots=(start_time, end_time))
        state = env.get_state()
        state_idx = agent.get_state_index(state)
        done = False
        ep_reward = 0
        
        while not done:
            valid_actions = [0] + [i+1 for i in range(len(env.pending_tasks))]
            valid_actions = [a for a in valid_actions if a < agent.max_actions]
            
            action = agent.choose_action(state_idx, valid_actions)
            next_state, reward, done, info = env.step(action)
            next_state_idx = agent.get_state_index(next_state)
            
            agent.update(state_idx, action, reward, next_state_idx, done)
            
            state = next_state
            state_idx = next_state_idx
            ep_reward += reward
            
        agent.decay_epsilon()
        agent.total_episodes += 1
        rewards.append(ep_reward)
        epsilons.append(agent.epsilon)
        
    agent.save_model("backend/q_table.npy")
    agent.avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
    
    improvement = 0.0
    if len(rewards) >= 20:
        first_10_avg = sum(rewards[:10]) / 10
        last_10_avg = sum(rewards[-10:]) / 10
        if first_10_avg != 0:
            improvement = ((last_10_avg - first_10_avg) / abs(first_10_avg)) * 100
        else:
            improvement = last_10_avg * 100

    return jsonify({
        "episodes_run": episodes,
        "rewards": rewards,
        "epsilons": epsilons,
        "avg_reward": agent.avg_reward,
        "epsilon": agent.epsilon,
        "improvement": improvement,
        "non_zero_q_values": int(np.count_nonzero(agent.q_table))
    })

@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.json or {}
    start_time = int(data.get('start_time') or 9)
    end_time = int(data.get('end_time') or 17)
    
    now = datetime.now()
    current_hour = now.hour
    current_time_str = now.strftime('%H:%M')
    
    if current_hour < start_time or current_hour >= end_time:
        return jsonify({
            "action_type": "break",
            "task_id": None,
            "task_name": None,
            "reasoning": f"It is currently {current_time_str}, which is outside your configured working hours ({start_time}:00 - {end_time}:00). Rest up!",
            "confidence": 1.0,
            "current_state": {
                "time_slot": current_hour,
                "energy_level": 3,
                "pending_count": 0,
                "urgent_count": 0
            }
        })
    
    pending_tasks = task_manager.get_pending_tasks()
    sorted_pending = sort_tasks(pending_tasks)
    
    env = DailyPlannerEnv(tasks=copy.deepcopy(sorted_pending), free_slots=(start_time, end_time))
    env.time_slot = current_hour
    env.energy_level = 3
    
    state = env.get_state()
    state_idx = agent.get_state_index(state)
    
    valid_actions = [0] + [i+1 for i in range(len(env.pending_tasks))]
    valid_actions = [a for a in valid_actions if a < agent.max_actions]
    
    action = agent.choose_best_action(state_idx, valid_actions)
    
    q_values = agent.q_table[state_idx, valid_actions]
    max_q = np.max(q_values) if len(q_values) > 0 else 0
    
    # Normalize confidence logic
    confidence = min(max(float(max_q) / 50.0, 0.1), 0.99)
    if len(valid_actions) == 1:
        confidence = 1.0 # Only break is available
        
    res = {
        "action_type": "break" if action == 0 else "work",
        "task_id": None,
        "task_name": None,
        "reasoning": "Energy is low or no optimal tasks, time for a break." if action == 0 else "High priority/urgent task available.",
        "current_state": {
            "time_slot": state[0],
            "energy_level": state[1],
            "pending_count": state[2],
            "urgent_count": state[3]
        },
        "confidence": confidence
    }
    
    if action != 0:
        task_idx = action - 1
        real_task = sorted_pending[task_idx]
        res["task_id"] = real_task["id"]
        res["task_name"] = real_task["name"]
        res["reasoning"] = f"Optimal Q-value suggests working on '{real_task['name']}'."
        
    return jsonify(res)

@app.route('/api/agent/stats', methods=['GET'])
def get_stats():
    stats = agent.get_stats()
    stats["model_saved"] = os.path.exists("backend/q_table.npy")
    return jsonify(stats)

@app.route('/api/agent/reset', methods=['POST'])
def reset_agent():
    agent.reset()
    if os.path.exists("backend/q_table.npy"):
        os.remove("backend/q_table.npy")
    return jsonify({"success": True})

@app.route('/api/simulate/day', methods=['POST'])
def simulate_day():
    data = request.json or {}
    start_time = int(data.get('start_time') or 9)
    end_time = int(data.get('end_time') or 17)
    env_tasks = sort_tasks(copy.deepcopy(task_manager.get_pending_tasks()))
    
    env = DailyPlannerEnv(tasks=env_tasks, free_slots=(start_time, end_time))
    state = env.get_state()
    done = False
    
    timeline = []
    total_reward = 0
    tasks_completed = 0
    
    while not done:
        state_idx = agent.get_state_index(state)
        valid_actions = [0] + [i+1 for i in range(len(env.pending_tasks))]
        valid_actions = [a for a in valid_actions if a < agent.max_actions]
        
        action = agent.choose_best_action(state_idx, valid_actions)
        
        hour = env.time_slot
        energy = env.energy_level
        
        next_state, reward, done, info = env.step(action)
        
        total_reward += reward
        if info.get("action_type") == "work":
            tasks_completed += 1
            duration = int(info['task'].get("duration", 1))
            action_str = f"Work: {info['task']['name']} ({duration}h)"
        else:
            duration = 1
            action_str = "Break (1h)"
            
        timeline.append({
            "hour": hour,
            "duration": duration,
            "action": action_str,
            "reward": reward,
            "energy": energy,
            "cumulative_reward": total_reward
        })
        
        state = next_state
        
    return jsonify({
        "timeline": timeline,
        "total_reward": total_reward,
        "tasks_completed": tasks_completed,
        "tasks_missed": len(env.pending_tasks)
    })

@app.route('/api/tasks/reset_day', methods=['POST'])
def reset_day():
    task_manager.reset_day()
    return jsonify({"success": True})

if __name__ == '__main__':
    app.run(port=5000)
