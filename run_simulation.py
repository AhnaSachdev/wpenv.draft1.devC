from environment import WhatsAppEnv
from agents import RandomAgent, RuleAgent, HeuristicAgent


def run_episode(env, agent):
    trajectory = []
    obs = env.reset()
    done = False

    while not done:
        action = agent.act(obs)
        next_obs, reward, done, info = env.step(action)
        trajectory.append((obs, action, reward, info))
        obs = next_obs

    return trajectory


if __name__ == "__main__":
    env = WhatsAppEnv()
    agent = HeuristicAgent()

    print("=== Running single episode ===")
    traj = run_episode(env, agent)

    for i, (obs, action, reward, info) in enumerate(traj):
        print(f"\nStep {i+1}")
        print(f"  Action : {action.action_type}")
        print(f"  Reward : {reward}")
        print(f"  Stage  : {obs.stage}")
        print(f"  Outcome: {info.get('outcome')}")

    print(f"\nFinal state: {env.state()}")
    print(f"Trajectory length: {len(traj)}")