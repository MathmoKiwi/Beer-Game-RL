import random
random.seed(10)
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.evaluation import evaluate_policy
from BG_RL_a1p_obs8_env import BeerGameEnv

vec_env = BeerGameEnv()

models_path = "model_a1p.zip"  # bundled copy of models/1723914734/660000.zip

model = RecurrentPPO.load(models_path, env=vec_env)

vec_env = model.get_env()
obs = vec_env.reset()

#print(model.policy)

mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=20)
print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")






