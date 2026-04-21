# Autonomous Daily Task Planner via RL

An AI-powered daily task planner that uses Reinforcement Learning (Q-Learning) to automatically recommend the optimal next task (or break) based on your schedule, energy levels, deadlines, and priorities.

## Project Structure
- `backend/app.py`: Flask API server.
- `backend/rl_agent.py`: Q-Learning agent implementation from scratch (NumPy).
- `backend/environment.py`: Simulated daily planner environment.
- `backend/task_manager.py`: Handles task persistence (CRUD).
- `frontend/index.html`: The fully vanilla HTML/JS/CSS frontend.

## Installation

1. Create a virtual environment (optional but recommended)
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. Open your terminal at the root directory of the project.
2. Start the Backend server:
   ```bash
   cd backend
   python app.py
   ```
   *Note: Ensure you run `app.py` from within the root or `backend` folder properly so paths align.* If running from root directory, use `python backend/app.py`.
3. The server will run at `http://localhost:5000`. You'll see startup instructions in your terminal indicating the model loaded successfully or started fresh.
4. Open `frontend/index.html` directly in your browser. (No separate server required for the frontend).

## Workflow

1. **Add Tasks**: Use the Task Panel on the left to add tasks with priority and deadlines.
2. **Train Agent**: In the Agent Panel, hit "Train Agent" to simulate N days of training.
3. **Get Recommendation**: Click "Get Recommendation" to let the agent evaluate your real tasks, the current hour, and your energy level. It will decide if you should work on a specific task or take a break.
4. **Simulate Full Day**: Watch how the agent plans an entire 24-hour cycle by clicking "Simulate Full Day" and view the step-by-step table timeline.

Enjoy your AI-powered task planning!
