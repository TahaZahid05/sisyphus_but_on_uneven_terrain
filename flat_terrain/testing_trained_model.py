import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def main():
    print("Loading Walker2d trained model...")
    
    # 1. Create the base environment
    env = DummyVecEnv([lambda: gym.make("Walker2d-v5", render_mode='human')])
    
    # 2. Load the normalization environment (CRITICAL!)
    env = VecNormalize.load("walker2d_training_env.pkl", env)
    env.training = False
    env.norm_reward = False
    
    # 3. Load the trained model
    model = PPO.load("Walker2d-v5-20M")
    
    print("Model loaded successfully! Starting visualization...")
    print("Press Ctrl+C to stop\n")
    
    episode_count = 0
    try:
        while True:
            obs = env.reset()
            total_reward = 0
            steps = 0
            
            for i in range(5000):  # Max steps per episode
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)

                # print(obs)
                print(info)
                total_reward += reward[0]
                steps += 1
                env.render()
                
                if done[0]:
                    break
            
            episode_count += 1
            print(f"Episode {episode_count}: {steps} steps, Reward: {total_reward:.2f}")
            
    except KeyboardInterrupt:
        print(f"\nStopped after {episode_count} episodes")
    finally:
        env.close()

if __name__ == "__main__":
    main()