# Practical 2 – Q-Learning Implementation
## Overview
In this practical, we implemented a **Q-Learning agent** to learn the best way to navigate a simple grid-world environment. The agent started with no prior knowledge and learned by trying actions, observing results, and updating a Q-table using the **Bellman equation**.

We used an **ε-greedy strategy** to balance:  
- **Exploration:** trying new actions to discover rewards  
- **Exploitation:** choosing the best-known actions to maximize reward  

The agent was trained for **10,000 episodes**, gradually improving its strategy through repeated practice.

## Implementation Steps
1. **Initialize** the Q-table with zeros.  
2. **Update Q-values** using the learning rate (α) and discount factor (γ).  
3. **Gradually reduce ε** to shift from exploration to exploitation.  
4. **Track performance** using rewards and visualize the Q-table.

## Training Results

### Reward Progress
![Q-Learning Training Progress](./images/training_progress.png)  
The moving-average reward curve shows steady improvement, stabilizing around **0.6–0.7** after many episodes.

### Q-Table Heatmap
![Final Q-Table Values](./images/q_table_heatmap.png)  
Brighter regions indicate stronger action preferences, while darker areas indicate low-value or rarely chosen actions.

### Terminal Output
Starting Q-learning training...
Episode 1000/10000, Average Reward: 0.200, Epsilon: 0.010
Episode 2000/10000, Average Reward: 0.180, Epsilon: 0.010
...
Episode 10000/10000, Average Reward: 0.590, Epsilon: 0.010
Training completed!

Q-Learning Agent Results (1000 episodes):
Success Rate: 74.1%
Average Reward: 0.7410

Comparison to Random Agent (~6% success rate):
Improvement: 12.3x better!

## Hyperparameters That Worked Well
- **Learning rate (α):** ~0.1  
- **Discount factor (γ):** 0.99  
- **Exploration rate (ε):** decayed gradually to 0.01  

Proper tuning was critical for stable and effective learning.

## Challenges
- Balancing exploration vs. exploitation  
- Handling fluctuating rewards in early episodes  
- Adjusting learning rate for stability and speed

## Key Takeaways
- Even simple Q-learning can learn strong strategies with enough episodes.  
- Gradual ε decay is important for transitioning from exploration to exploitation.  
- The Q-table provides a clear view of the agent’s learned knowledge.

## Reflection
Q-Learning is a powerful method for learning policies without a model of the environment. Unlike a random agent, the Q-learning agent learned structured decision-making and improved over time, demonstrating how reinforcement learning can learn autonomously through trial and error.


