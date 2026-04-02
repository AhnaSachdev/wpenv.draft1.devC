from environment import WhatsAppEnv
from agents import RandomAgent, RuleAgent, HeuristicAgent
from run_simulation import run_episode
from graders import grade_task1, grade_task2, grade_task3


def evaluate(agent_class, n=20, seed=42):
    env = WhatsAppEnv()
    env.seed(seed)
    agent = agent_class()

    t1_scores, t2_scores, t3_scores = [], [], []

    for _ in range(n):
        traj = run_episode(env, agent)
        t1_scores.append(grade_task1(traj))
        t2_scores.append(grade_task2(traj))
        t3_scores.append(grade_task3(traj))

    print(f"\nAgent: {agent_class.__name__} | Episodes: {n}")
    print(f"  Task 1 avg score : {sum(t1_scores)/n:.3f}")
    print(f"  Task 2 avg score : {sum(t2_scores)/n:.3f}")
    print(f"  Task 3 avg score : {sum(t3_scores)/n:.3f}")


if __name__ == "__main__":
    for AgentClass in [RandomAgent, RuleAgent, HeuristicAgent]:
        evaluate(AgentClass, n=20)