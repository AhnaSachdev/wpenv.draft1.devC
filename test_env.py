from environment import WhatsAppEnv
from models import Action

env = WhatsAppEnv()

obs = env.reset()
print("Initial:", obs)

for i in range(10):
    action = Action(action_type="ASK_QUESTION")

    obs, reward, done, _ = env.step(action)

    print("\nStep:", i)
    print("Obs:", obs)
    print("Reward:", reward)

    if done:
        print("Conversation ended")
        break