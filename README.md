# Autonomous Traffic Optimization using Reinforcement Learning

Phase 2 Execution – Python R&D Winter Internship'25 @console.success

## Simulation Environment
Custom PyGame-based 4-way intersection with stochastic vehicle arrivals and visible traffic queues.

## RL Agent
- Algorithm: Deep Q-Network (DQN)
- State: Vehicles per lane, waiting time per lane, ambulance flag
- Action: Switch between NS and EW green signals
- Reward: Negative cumulative waiting time with emergency priority

## Adaptive Logic
Emergency vehicles trigger immediate green signal clearance.

## Results
AI-based controller reduces cumulative waiting time compared to static timer control.

## Demo
YouTube: https://youtu.be/COPiiPqp6xQ
