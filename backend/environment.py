import random

class DailyPlannerEnv:
    def __init__(self, tasks=None, free_slots=(9, 17)):
        self.state_space_dims = (24, 5, 11, 6) # time, energy, pending, urgent
        self.max_actions = 12
        self.free_slots = free_slots
        self.reset(tasks)

    def reset(self, tasks=None):
        self.time_slot = self.free_slots[0] if self.free_slots else 8
        self.energy_level = random.randint(2, 4)
        self.pending_tasks = tasks if tasks is not None else []
        self.tasks_worked_consecutively = 0
        return self.get_state()

    def get_state(self):
        pending_count = min(len(self.pending_tasks), 10)
        
        urgent_count = 0
        for t in self.pending_tasks:
            deadline = t.get("deadline")
            if deadline:
                try:
                    dh = int(deadline.split(":")[0])
                    if 0 <= (dh - self.time_slot) <= 2:
                        urgent_count += 1
                except:
                    pass
        urgent_count = min(urgent_count, 5)
        
        capped_time = min(self.time_slot, 23)
        return (capped_time, self.energy_level, pending_count, urgent_count)

    def step(self, action):
        reward = 0
        done = False
        info = {}
        duration = 1

        is_free_time = True
        if self.free_slots:
            if self.time_slot < self.free_slots[0] or self.time_slot >= self.free_slots[1]:
                is_free_time = False

        if action == 0:
            # Take a break
            self.tasks_worked_consecutively = 0
            if self.energy_level == 4:
                reward -= 1 # wasteful
            elif self.energy_level <= 1:
                reward += 2 # good break
            self.energy_level = min(4, self.energy_level + 1)
            info["action_type"] = "break"
            
            if not is_free_time:
                # Breaks outside working hours are natural, no penalty
                pass
        else:
            # Work on task i
            task_idx = action - 1
            if task_idx < len(self.pending_tasks):
                task = self.pending_tasks.pop(task_idx)
                info["action_type"] = "work"
                info["task"] = task
                self.tasks_worked_consecutively += 1
                duration = int(task.get("duration", 1))
                
                deadline = task.get("deadline")
                missed = False
                urgent = False
                if deadline:
                    try:
                        dh = int(deadline.split(":")[0])
                        if self.time_slot + duration > dh:
                            missed = True
                        elif (dh - self.time_slot) <= 2:
                            urgent = True
                    except:
                        pass
                
                if not is_free_time:
                    reward -= 10 # Massive penalty for working outside free slots
                    
                if missed:
                    reward -= 8 # completed past deadline
                elif urgent:
                    reward += 15 # urgent on time
                elif deadline:
                    reward += 10 # on time
                else:
                    reward += 5 # no deadline

                if self.tasks_worked_consecutively >= 4:
                    reward -= 3 # overworking
                
                if self.tasks_worked_consecutively % 2 == 0:
                    self.energy_level = max(0, self.energy_level - 1)
            else:
                reward -= 5 # invalid action
                info["action_type"] = "invalid"

        # penalty for tasks missed this time block
        for t in self.pending_tasks:
            deadline = t.get("deadline")
            if deadline:
                try:
                    dh = int(deadline.split(":")[0])
                    if self.time_slot <= dh < self.time_slot + duration: 
                        reward -= 8
                except:
                    pass

        self.time_slot += duration
        if self.time_slot >= 23 or (self.free_slots and self.time_slot >= self.free_slots[1]):
            done = True

        return self.get_state(), reward, done, info
