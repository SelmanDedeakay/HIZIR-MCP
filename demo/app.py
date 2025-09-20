import streamlit as st
from agent.main_agent import MainAgent
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import folium
from streamlit_folium import st_folium
import json

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Agent Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .stChat {
        max-width: 900px;
        margin: 0 auto;
    }
    .earthquake-map {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "message_maps" not in st.session_state:
        st.session_state.message_maps = {}  # Mesaj ID'leri ile haritaları eşleştir
    if "agent" not in st.session_state:
        try:
            st.session_state.agent = MainAgent()
            st.session_state.agent_initialized = True
        except Exception as e:
            st.error(f"Failed to initialize agent: {str(e)}")
            st.session_state.agent_initialized = False

def display_message_with_map(message, message_id):
    """Mesajı ve varsa haritasını göster"""
    if message["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            # Mesaj içeriğini göster
            st.markdown(message["content"])
            
            # Eğer bu mesaj için harita varsa göster
            if message_id in st.session_state.message_maps:
                map_obj = st.session_state.message_maps[message_id]
                if map_obj:
                    st.markdown("---")
                    st.markdown("### 🗺️ Deprem Haritası")
                    
                    # Folium haritasını göster
                    with st.container():
                        st_folium(
                            map_obj,
                            width=800,
                            height=400,
                            returned_objects=[],
                            key=f"map_{message_id}"
                        )

def display_chat_history():
    """Display chat history with maps."""
    for idx, message in enumerate(st.session_state.messages):
        display_message_with_map(message, idx)

def convert_messages_to_langchain():
    """Convert Streamlit messages to LangChain format."""
    langchain_messages = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            langchain_messages.append(HumanMessage(content=msg["content"]))
        else:
            langchain_messages.append(AIMessage(content=msg["content"]))
    return langchain_messages

def main():
    # Header
    st.title("🤖 AI Agent powered by Gemini & LangGraph")
    st.markdown("---")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API Key Status
        api_key_status = "✅ Connected" if os.getenv("GOOGLE_API_KEY") else "❌ Not Set"
        st.info(f"API Key Status: {api_key_status}")
        
        # Agent Status
        if st.session_state.get("agent_initialized", False):
            agent_status = st.session_state.agent.get_agent_status()
            
            st.success("✅ Manager Agent (Gemini) Active")
            
            if agent_status["sub_agents"]:
                st.markdown("**Sub-Agents:**")
                for name, info in agent_status["sub_agents"].items():
                    with st.expander(f"📊 {info['name']}"):
                        st.write(f"Status: {info['status']}")
                        st.write("Capabilities:")
                        for cap in info['capabilities']:
                            st.write(f"• {cap}")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.message_maps = {}
            st.rerun()
        
        # About section
        st.markdown("---")
        st.header("About")
        st.markdown("""
        **Multi-Agent System:**
        - 🧠 **Manager**: Gemini 2.0
        - 🌍 **Earthquake Expert**: Phi4
        - 🗺️ **Interactive Maps**: Folium
        
        Deprem bilgileri Kandilli Rasathanesi'nden alınır.
        """)
    
    # Main chat interface
    if not st.session_state.get("agent_initialized", False):
        st.error("⚠️ Agent not initialized. Please check your API key.")
        return
    
    # Display chat history
    display_chat_history()
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        
        # Get agent response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                try:
                    # Convert messages to LangChain format
                    langchain_messages = convert_messages_to_langchain()[:-1]
                    
                    # Get response from agent (internal method to get map too)
                    # For this, we need to modify the agent slightly
                    result = st.session_state.agent.run_with_details(prompt, langchain_messages)
                    
                    response = result["response"]
                    earthquake_map = result.get("map", None)
                    
                    # Display response
                    st.markdown(response)
                    
                    # Store message
                    message_idx = len(st.session_state.messages)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # If there's a map, display it and store it
                    if earthquake_map:
                        st.session_state.message_maps[message_idx] = earthquake_map
                        
                        st.markdown("---")
                        st.markdown("### 🗺️ Deprem Haritası")
                        
                        with st.container():
                            st_folium(
                                earthquake_map,
                                width=800,
                                height=400,
                                returned_objects=[],
                                key=f"map_new_{message_idx}"
                            )
                    
                except Exception as e:
                    error_message = f"Sorry, I encountered an error: {str(e)}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()