import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def main():
    # Create environment
    env = DummyVecEnv([lambda: gym.make("Walker2d-v5", render_mode='human', xml_file="/home/taha/Desktop/envs/assets/walker2d_terrain_zain.xml")])
    
    # Load normalization stats
    env = VecNormalize.load("CustomWalker2d_training_env_zain.pkl", env)
    env.training = False
    env.norm_reward = False

    # Load model
    model = PPO.load("CustomWalker2d-v5-20M_zain")

    episode_count = 0
    try:
        while True:
            obs = env.reset()
            total_reward = 0
            steps = 0
            done = [False]
            
            while not done[0] and steps < 5000:  # Max steps per episode
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)

                # Print first environment's info
                if info and len(info) > 0:
                    print(f"Step {steps}: {info[0]}")
                
                total_reward += reward[0]
                steps += 1
                env.render()
            
            episode_count += 1
            print(f"Episode {episode_count}: {steps} steps, Reward: {total_reward:.2f}")
            
    except KeyboardInterrupt:
        print(f"\nStopped after {episode_count} episodes")
    finally:
        env.close()

if __name__ == "__main__":
    main()