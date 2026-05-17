# Streamlit UI, GPT/DALL·E/Whisper integration, RL, scoring, datasets, SQLite persistence

import os
import openai
import json
import random
import numpy as np
import pandas as pd
import streamlit as st
import sqlite3

import sys
import urllib.parse
from openai import OpenAI

# Add Agent4Edu to path
sys.path.append(os.path.join(os.getcwd(), "agent4edu_core", "Code"))

from stu_profile import Profile
from memory import Memory
from action import AgentAction
from utils import load_json

# ------------------- Configuration -------------------
api_key = "ollama"
base_url = "http://localhost:11434/v1"
model_name = "qwen2.5:3b"

client = OpenAI(
    base_url=base_url,
    api_key=api_key
) if api_key else None
DB_PATH = "algaed_users.db"

# ---------------- Database Setup ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    profile TEXT,
                    progress TEXT,
                    q_table TEXT
                )''')
    # Check if q_table column exists, if not add it (migration path)
    try:
        c.execute("ALTER TABLE users ADD COLUMN q_table TEXT")
    except sqlite3.OperationalError:
        pass # Column already exists
    conn.commit()
    conn.close()

def save_user_q_table(username, q_table):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE users SET q_table=? WHERE username=?", (json.dumps(q_table), username))
    conn.commit()
    conn.close()

def get_user_q_table(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT q_table FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    if row and row[0]:
        return json.loads(row[0])
    return {a: 0.0 for a in ["simplify_text", "add_visual", "add_audio", "repeat_with_hints"]}

def save_user_progress(username, topic, score):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT progress FROM users WHERE username=?", (username,))
    row = c.fetchone()
    progress = json.loads(row[0]) if row and row[0] else {}
    progress[topic] = score
    c.execute("UPDATE users SET progress=? WHERE username=?", (json.dumps(progress), username))
    conn.commit()
    conn.close()

def get_user_profile(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT profile FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    return json.loads(row[0]) if row and row[0] else user_profile_example()

def get_user_progress(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT progress FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    return json.loads(row[0]) if row and row[0] else {}

def save_user_profile(username, profile):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("REPLACE INTO users (username, profile, progress) VALUES (?, ?, ?)",
              (username, json.dumps(profile), json.dumps({})))
    conn.commit()
    conn.close()

def load_all_users():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT username, profile, progress FROM users", conn)
    conn.close()
    return df

# ---------------- GPT Modules ----------------
def generate_simplified_text(prompt, temperature=0.7):
    if client is None:
        return f"[MOCK TEXT] Simulated response since no API Key was provided. Your prompt was: {prompt[:50]}..."
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are an educational assistant simplifying content for students with disabilities."},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature
    )
    return response.choices[0].message.content.strip()

def generate_quiz(topic):
    prompt = f"Create a short 3-question multiple choice quiz on {topic}. Do NOT include the answers or an answer key in your response."
    return generate_simplified_text(prompt)

# ---------------- DALL·E & Whisper ----------------
def generate_visual(prompt):
    encoded_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?nologo=true"
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        with urllib.request.urlopen(req) as response:
            return response.read()
    except Exception:
        return None

def generate_audio(text, lang="en"):
    from gtts import gTTS
    audio = gTTS(text=text, lang=lang)
    audio.save("output.mp3")
    return "output.mp3"

# ---------------- User Profile Simulation ----------------
def user_profile_example():
    return {
        "user_id": "student123",
        "cognitive_level": "medium",
        "visual_impairment": False,
        "auditory_impairment": True,
        "preferred_modality": "visual",
        "attention_span": "short",
        "learning_challenges": ["ADHD"]
    }

def adapt_content(profile, content, topic=None, progress=None):
    # Check if the user has taken a quiz on this topic and scored poorly (< 0.5)
    if progress and progress.get(topic, 1.0) < 0.5:
        content = generate_simplified_text("Explain this concept in exactly ONE very simple, easy-to-understand sentence: " + content)
        content = "⚠️ [Ultra-Simplified Review Mode triggered due to low quiz score] ⚠️\n\n" + content
    elif profile.get("attention_span") == "short":
        content = generate_simplified_text("Summarize in 3 bullet points: " + content)
        
    if profile.get("auditory_impairment"):
        content += "\n\n*[System: Captions enabled. Avoid audio-only instructions.]*"
    return content

# ---------------- RL Engine ----------------
class SimpleRLAgent:
    def __init__(self, actions, q_table=None):
        self.q_table = q_table if q_table is not None else {a: 0.0 for a in actions}
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.exploration_rate = 0.2
        self.replay_buffer = []  # Store (k, E, tau) breakdown

    def load_pretrained_dataset(self):
        """
        DEPRECATED: We are pivoting to dynamic Agent4Edu simulation instead of static offline datasets.
        """
        pass

    def select_action(self):
        if random.random() < self.exploration_rate:
            return random.choice(list(self.q_table.keys()))
        return max(self.q_table, key=self.q_table.get)

    def update(self, action, metrics):
        """
        metrics: dict containing 'k', 'E', 'tau', and 'reward'
        """
        self.replay_buffer.append({"action": action, **metrics})
        reward = metrics["reward"]
        
        q = self.q_table[action]
        max_q = max(self.q_table.values()) if self.q_table else 0
        self.q_table[action] = q + self.learning_rate * (reward + self.discount_factor * max_q - q)

def evaluate_performance(agent):
    """
    Calculates pedagogical metrics from the replay buffer.
    """
    if not agent.replay_buffer:
        return {}
    
    # Calculate averages
    avg_k = sum(m['k'] for m in agent.replay_buffer) / len(agent.replay_buffer)
    avg_E = sum(m['E'] for m in agent.replay_buffer) / len(agent.replay_buffer)
    avg_tau = sum(m['tau'] for m in agent.replay_buffer) / len(agent.replay_buffer)
    avg_reward = sum(m['reward'] for m in agent.replay_buffer) / len(agent.replay_buffer)
    
    # Policy Stability: Most frequent action's ratio
    actions = [m['action'] for m in agent.replay_buffer]
    if actions:
        most_common_count = max(actions.count(a) for a in set(actions))
        stability = most_common_count / len(actions)
    else:
        stability = 0.0
        
    return {
        "avg_k": avg_k,
        "avg_E": avg_E,
        "avg_tau": avg_tau,
        "avg_reward": avg_reward,
        "stability": stability
    }

def simulate_engagement(action):
    return random.uniform(0.4, 1.0)

# ---------------- Quiz Scoring ----------------
def score_quiz(quiz_content, user_answers_string):
    if client is None:
        return 0.5  # Mock score
    prompt = f"""You are a strict, objective teacher grading a 3-question multiple-choice quiz.
Here is the quiz text:
{quiz_content}

Here are the student's typed answers:
{user_answers_string}

INSTRUCTIONS:
1. Privately solve the quiz to determine the true correct answers.
2. Compare the student's answers to the true answers.
3. Calculate their exact score: (number of correct answers) / (total questions).
4. Do NOT be polite. If they got everything wrong, the score is exactly 0.0.
5. Provide ONLY the final decimal number (e.g., 0.0, 0.33, 0.66, 1.0) and absolutely no other text, punctuation, or letters."""
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return float(response.choices[0].message.content.strip())
    except Exception:
        return 0.0

# ---------------- Simulator Data Helpers ----------------
def get_random_simulator_topic():
    """
    Pulls a random topic/exercise from the simulator's data files.
    """
    DATA_PATH = os.path.join("agent4edu_core", "data", "demo")
    try:
        all_logs = load_json(f"{DATA_PATH}/stu_logs.json")
        # Flatten all logs from all users to get a pool of exercises
        exercise_pool = []
        for user in all_logs:
            exercise_pool.extend(user.get("logs", []))
        
        if not exercise_pool:
            return "Photosynthesis", "Explain how plants make food from sunlight."
        
        exer = random.choice(exercise_pool)
        return exer.get("know_name", "General Lesson"), exer.get("exer_content", "")
    except Exception as e:
        print(f"Error loading topics: {e}")
        return "Photosynthesis", "Explain how plants make food from sunlight."

def apply_rl_strategy_to_topic(content, strategy):
    """
    Main Adaptation-Simplification logic. 
    Transforms the raw topic content based on the RL Agent's chosen strategy.
    """
    if strategy == "simplify_text":
        prompt = f"Simplify the following educational content for a student with learning challenges. Make it clear and use simple words:\n\n{content}"
    elif strategy == "add_visual":
        prompt = f"Explain the following content briefly and describe what kind of diagram would help visualize it:\n\n{content}"
    elif strategy == "add_audio":
        prompt = f"Explain the following content in a conversational tone suitable for a short audio lesson:\n\n{content}"
    elif strategy == "repeat_with_hints":
        prompt = f"Explain the following content and add 2 helpful hints to solve it:\n\n{content}"
    else:
        return content

    return generate_simplified_text(prompt)

# ---------------- Agent4Edu Framework Bridge ----------------
def ask_agent4edu_student_framework(quiz_content, teaching_strategy, know_name_val="Photosynthesis"):
    """
    Directly uses the Agent4Edu Research Framework's Multi-Task Simulation.
    """
    DATA_PATH = os.path.join("agent4edu_core", "data", "demo")
    
    # Load required framework data
    KCG = load_json(f"{DATA_PATH}/kcg.json")
    know_course_list = load_json(f"{DATA_PATH}/know_course_list.json")
    know_name_dict = load_json(f"{DATA_PATH}/know_name_list.json")
    
    # Initialize Research Modules
    # We use Student 99 (The ADHD Persona we injected)
    profile = Profile(99) 
    memory = Memory(KCG, know_course_list, know_name_dict)
    action_engine = AgentAction(profile, memory)
    
    # Construct a "Practice Record" that the Research Framework understands
    practice_record = {
        "exer_content": quiz_content,
        "know_name": know_name_val,
        "course": "General Science",
        "score": 1 # We assume success for the simulation step to see if the AGENT predicts success
    }
    
    # Run the Research Step (Task 1: Decide, Task 2: Identify, Task 3: Solve, Task 4: Predict)
    # The framework returns (ans, raw_resp, corrective, summary)
    ans, raw_resp, corrective, summary = action_engine.simulate_step(
        practice_record, 
        time_step=1, 
        similarity_fn=memory.reinforce
    )
    
    # Determine the "Score" based on the Brain's Task 4 (Predictive success)
    # If the simulated student's "Task 4" is 'Yes', they learned!
    learned = 1.0 if ans.get('task4', '').strip().lower() == 'yes' else 0.0
    return learned, ans

# ---------------- Dataset Loader ----------------
def load_dataset(name):
    path = f"data/{name}.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df.head(10)
    else:
        return pd.DataFrame()

# ---------------- Streamlit UI ----------------
def main():
    init_db()
    st.set_page_config(page_title="ALGA-Ed Demo", layout="wide")
    st.title("ALGA-Ed: Adaptive Learning for Disabilities")
    
    # 1. Define username FIRST so the rest of the app can use it
    with st.sidebar:
        st.header("👤 User Login")
        username = st.text_input("Username", value="student123")
    
    # 2. Load the Q-Table for this specific username
    if "q_table" not in st.session_state:
        st.session_state["q_table"] = get_user_q_table(username)
        st.session_state["rl_is_pretrained"] = any(v != 0.0 for v in st.session_state["q_table"].values())
    
    rl_agent = SimpleRLAgent(["simplify_text", "add_visual", "add_audio", "repeat_with_hints"], st.session_state["q_table"])
    
    # Execute the EdNet & ASSISTments dataset initialization
    if not st.session_state.get("rl_is_pretrained", False):
        rl_agent.load_pretrained_dataset()
        st.session_state["rl_is_pretrained"] = True

    if client is None:
        st.warning("⚠️ Running in MOCK Mode: No GROQ_API_KEY was found, so the app will use simulated text. Images will still be generated via Pollinations!")

    topic = st.text_input("Enter a topic to learn", value="photosynthesis")
    user_profile = get_user_profile(username)
    user_progress = get_user_progress(username)

    with st.sidebar:
        if st.button("Create/Update User"):
            profile = user_profile_example()
            save_user_profile(username, profile)
            st.success("User profile saved.")

        if st.checkbox("📊 Admin Dashboard"):
            st.subheader("All Users (Admin View)")
            st.dataframe(load_all_users())
            
            st.markdown("### Agent4Edu Simulator")
            if st.button("▶️ Run Agent4Edu Simulated Training"):
                with st.spinner("Initializing Agent4Edu Generative LLM Persona (ADHD Profile)..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    rl_agent.replay_buffer = [] # Reset buffer for new training run
                    for i in range(50):  # Using 50 episodes as requested
                        # 1. Simulator picks a topic from files
                        sim_topic_name, sim_topic_content = get_random_simulator_topic()
                        
                        # 2. RL Agent chooses a strategy
                        sim_action = rl_agent.select_action()
                        
                        status_text.text(f"Iteration {i+1}/50: Training on '{sim_topic_name}'...")
                        
                        # 3. Apply the strategy (Simplify/Adapt) to the topic
                        adapted_content = apply_rl_strategy_to_topic(sim_topic_content, sim_action)
                        
                        # 4. Create the Quiz based on the adapted content
                        sim_quiz = generate_quiz(adapted_content)
                        
                        # 5. Simulator Student tries to solve
                        # We get sim_raw (Task 1-4) to extract k, E, tau
                        _, sim_raw = ask_agent4edu_student_framework(sim_quiz, sim_action, sim_topic_name)
                        
                        # 6. Extract pedagogical metrics (k, E, tau)
                        k = 1.0 if sim_raw.get('task4', '').strip().lower() == 'yes' else 0.0
                        E = 1.0 if sim_raw.get('task1', '').strip().lower() == 'yes' else 0.0
                        # tau (Efficiency): Shorter explanations that lead to success are better
                        # We use response length as an inverse proxy (capped at 1.0)
                        resp_len = len(sim_raw.get('task3', ''))
                        tau = max(0.1, 1.0 - (resp_len / 2000)) 
                        
                        # Composite Reward calculation (Weighted sum)
                        reward = (0.5 * k) + (0.3 * E) + (0.2 * tau)
                        
                        metrics = {"k": k, "E": E, "tau": tau, "reward": reward}
                        
                        # 7. Update the RL Agent
                        rl_agent.update(sim_action, metrics)
                        progress_bar.progress((i + 1) / 50)
                    
                    # Compute final report
                    perf = evaluate_performance(rl_agent)
                    save_user_q_table(username, st.session_state["q_table"])
                    status_text.empty()
                    st.success("✅ Training Complete!")
                    
                    # Display Analytics Report
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Avg Correctness (k)", f"{perf.get('avg_k', 0):.2f}")
                    col2.metric("Avg Engagement (E)", f"{perf.get('avg_E', 0):.2f}")
                    col3.metric("Avg Efficiency (τ)", f"{perf.get('avg_tau', 0):.2f}")
                    
                    col4, col5 = st.columns(2)
                    col4.metric("Total Avg Reward", f"{perf.get('avg_reward', 0):.2f}")
                    col5.metric("Policy Stability", f"{perf.get('stability', 0):.2f}")
                    st.session_state["rl_is_pretrained"] = True
            
        st.sidebar.markdown("---")
        if st.session_state.get("rl_is_pretrained"):
            st.sidebar.success("✅ **Agent Status: TRAINED**\n\n*Pipeline: Agent4Edu*\n\n*(Agent trained via Gen-AI Simulated ADHD Student)*")

    if st.button("Generate Personalized Content"):
        action = rl_agent.select_action()
        st.session_state["last_action"] = action
        st.info(f"🤖 **RL Agent Strategy Applied:** `{action}`")
        
        with st.spinner("Generating..."):
            st.subheader("📘 Adapted Content")
            
            if action == "simplify_text":
                adapted = generate_simplified_text("Explain this concept in exactly ONE very easy sentence: " + topic)
                st.write(adapted)
            elif action == "repeat_with_hints":
                adapted = generate_simplified_text("Summarize the most important facts about: " + topic)
                adapted += f"\n\n**💡 Hint:** Pay special attention to the core concepts!"
                st.write(adapted)
            elif action == "add_visual":
                st.info(f"Visual Strategy Selected. Study the image carefully to understand {topic}.")
                image_bytes = generate_visual(f"educational diagram illustrating {topic}")
                if image_bytes:
                    st.image(image_bytes, use_column_width=True, caption=f"Visual Aid for {topic}")
                else:
                    st.error("Visual generation failed to load from Pollinations.")
            elif action == "add_audio":
                st.info("Audio Strategy Selected. Listen to the custom audio lesson below.")
                audio_text = generate_simplified_text("Explain " + topic + " clearly and simply in 2 sentences.")
                audio_path = generate_audio(audio_text)
                if audio_path:
                    st.success("🔊 Audio teaching strategy active! Listen below:")
                    st.audio(audio_path, format="audio/mp3")
                else:
                    st.error("Audio generation failed! (Ensure gTTS is installed)")

    if st.button("Generate Quiz"):
        st.session_state["quiz_generated_for"] = topic
        st.session_state["quiz_content"] = generate_quiz(topic)

    if st.session_state.get("quiz_generated_for"):
        st.subheader("📝 Quiz")
        st.text_area("Quiz", st.session_state["quiz_content"], height=200)
        user_answers = st.text_input("Enter your answers (for example: a, c, b)")
        if st.button("Submit Quiz"):
            with st.spinner("Grading with AI..."):
                score = score_quiz(st.session_state["quiz_content"], user_answers)
            save_user_progress(username, topic, score)
            st.success(f"Quiz Score: {score*100:.1f}% saved!")
            
            if "last_action" in st.session_state:
                action = st.session_state["last_action"]
                rl_agent.update(action, score)
                st.session_state["q_table"] = rl_agent.q_table
                save_user_q_table(username, st.session_state["q_table"])
                st.success(f"📈 RL Agent learned! It received a Reward of {score:.2f} for using strategy '{action}' (Memory saved to DB)")

            if score < 0.5:
                # Automatically let RL choose a new strategy since the last one failed
                new_action = rl_agent.select_action()
                
                # If it happens to be the same, force a different one so the user actually sees a change
                if new_action == st.session_state.get("last_action"):
                    available = [a for a in ["simplify_text", "add_visual", "add_audio", "repeat_with_hints"] if a != new_action]
                    new_action = random.choice(available)

                st.error(f"⚠️ It looks like the previous strategy didn't work well! The RL Agent is adapting and trying a new strategy: **{new_action}**")
                
                with st.spinner("Applying new learning strategy..."):
                    if new_action == "simplify_text":
                        st.info(generate_simplified_text("Explain this concept in exactly ONE very easy sentence: " + topic))
                    elif new_action == "repeat_with_hints":
                        st.info(f"**💡 Hint for the next quiz on {topic}:**")
                        st.info(generate_simplified_text(f"Explain the most important core concept of {topic} to help someone pass a test."))
                    elif new_action == "add_audio":
                        st.info("Generating your custom audio lesson...")
                        audio_text = generate_simplified_text("Explain " + topic + " clearly and simply in 2 sentences.")
                        audio_path = generate_audio(audio_text)
                        if audio_path:
                            st.success("🔊 Audio teaching strategy active! Listen below:")
                            st.audio(audio_path, format="audio/mp3")
                        else:
                            st.error("Audio generation failed! (Ensure gTTS is installed)")

                # The new action becomes the last action so the next quiz submission grades THIS action
                st.session_state["last_action"] = new_action

            # Reset the quiz state after successful submission
            st.session_state["quiz_generated_for"] = None

    st.subheader("🧠 RL Agent Memory (Q-Table)")
    st.write("This chart shows what teaching strategy the AI thinks works best for you!")
    q_df = pd.DataFrame(list(st.session_state["q_table"].items()), columns=["Action", "Expected Reward"])
    st.bar_chart(q_df.set_index("Action"))

    st.subheader("📂 Dataset Preview")
    dataset_name = st.selectbox("Choose dataset", ["ednet_sample", "assistments_sample"])
    df = load_dataset(dataset_name)
    st.dataframe(df)

    st.subheader("📈 Your Progress Chart")
    user_progress = get_user_progress(username) # Re-fetch so it updates immediately after submit
    if user_progress:
        chart_data = pd.DataFrame({"Topic": list(user_progress.keys()), "Score": list(user_progress.values())})
        st.bar_chart(chart_data.set_index("Topic"))

    st.subheader("🔁 Retest Suggestions")
    weak_topics = [t for t, s in user_progress.items() if s < 0.6]
    if weak_topics:
        st.warning(f"Consider retesting on: {', '.join(weak_topics)}")
        if st.button("Retest Me On a Weak Topic"):
            retest_topic = random.choice(weak_topics)
            st.info(f"Retesting Topic: {retest_topic}")
            retest_quiz = generate_quiz(retest_topic)
            st.text_area("Retest Quiz", retest_quiz, height=200)

    st.subheader("🧑‍🏫 Caregiver Notes")
    caregiver_note = st.text_area("Leave notes or observations for this student")
    if st.button("Save Note"):
        st.success("Note saved (mock save, not yet linked to DB).")


if __name__ == "__main__":
    main()
