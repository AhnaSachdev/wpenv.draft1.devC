from models import Action, Observation, State
import random

class WhatsAppEnv:

    def __init__(self):
        self._state = None
        self.chat_history = []

    def reset(self):
        # initialize state
        self._state = State(
            user_type=random.choice(["normal", "price_sensitive"]),
            conversion_prob=0.5,
            stage="inquiry",
            patience=1.0,
            trust=0.5,
            step_count=0
        )

        self.chat_history = []

        return Observation(
            chat_history=self.chat_history,
            intent="unknown",
            stage=self._state.stage,
            sentiment=0.0,
            step_count=0
        )

    def state(self):
        return self._state

    def step(self, action: Action):
        state = self._state
        state.step_count += 1


        # 1. Process Action


        agent_msg = action.action_type
        self.chat_history.append(f"Agent: {agent_msg}")


        # 2. Simulate user response


        user_msg, sentiment_change = self._simulate_user(action)

        self.chat_history.append(f"User: {user_msg}")


        # 3. Update internal state


        state.trust = max(0.0, min(1.0, state.trust + sentiment_change))
        state.patience -= 0.1

        # stage progression
        if state.stage == "inquiry" and state.trust > 0.6:
            state.stage = "consideration"
        elif state.stage == "consideration" and state.trust > 0.8:
            state.stage = "decision"

        # conversion probability
        if action.action_type == "OFFER_DISCOUNT":
            state.conversion_prob += 0.1
        elif action.action_type == "DELAY_RESPONSE":
            state.conversion_prob -= 0.1

        state.conversion_prob = max(0.0, min(1.0, state.conversion_prob))


        # 4. Compute reward


        reward = sentiment_change

        if action.action_type == "SPAM":
            reward -= 1

        # bonus for reaching decision stage
        if state.stage == "decision":
            reward += 0.5


        # 5. Done condition

        done = False

        if state.patience <= 0:
            done = True
            reward -= 1  # user left

        if state.step_count >= 10:
            done = True

        # 6. Build observation

        observation = Observation(
            chat_history=self.chat_history,
            intent=self._infer_intent(action),
            stage=state.stage,
            sentiment=sentiment_change,
            step_count=state.step_count
        )

        return observation, reward, done, {}
    
    def _simulate_user(self, action: Action):

        state = self._state

        if state.user_type == "price_sensitive":

            if action.action_type == "GIVE_PRICE":
                return "Too expensive", -0.2

            if action.action_type == "OFFER_DISCOUNT":
                return "Okay, sounds better", +0.3

            if action.action_type == "ASK_QUESTION":
                return "What’s the price?", +0.1

        # normal user
        if action.action_type == "ASK_QUESTION":
            return "Tell me more", +0.2

        if action.action_type == "GIVE_PRICE":
            return "Hmm okay", +0.1

        if action.action_type == "DELAY_RESPONSE":
            return "Are you there?", -0.3

        return "Not sure", 0.0
    def _infer_intent(self, action: Action):

        if action.action_type == "GIVE_PRICE":
            return "price"

        if action.action_type == "OFFER_DISCOUNT":
            return "purchase"

        return "inquiry"