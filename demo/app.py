import streamlit as st
from agent.main_agent import MainAgent
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import folium
from streamlit_folium import st_folium
import json
from typing import List, Dict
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
    .video-container {
        border: 2px solid #ff6b6b;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    </style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "message_maps" not in st.session_state:
        st.session_state.message_maps = {}
    if "message_videos" not in st.session_state:
        st.session_state.message_videos = {}
    if "agent" not in st.session_state:
        try:
            st.session_state.agent = MainAgent()
            st.session_state.agent_initialized = True
        except Exception as e:
            st.error(f"Failed to initialize agent: {str(e)}")
            st.session_state.agent_initialized = False
def display_multiple_videos(videos_data: List[Dict], message_id: int):
    """Birden fazla videoyu göster"""
    st.markdown("---")
    st.markdown("### 🎥 Kamera Kayıtları")
    
    # Grid layout için kolonlar
    cols = st.columns(min(len(videos_data), 3))
    
    for idx, video_info in enumerate(videos_data):
        col_idx = idx % 3
        with cols[col_idx]:
            # Konum başlığı
            if video_info.get("earthquake"):
                st.error(f"🚨 {video_info['location']}")
            else:
                st.success(f"✅ {video_info['location']}")
            
            # Video göster
            if os.path.exists(video_info["path"]):
                with open(video_info["path"], 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                
                # İndirme butonu
                st.download_button(
                    label=f"📥 İndir",
                    data=video_bytes,
                    file_name=os.path.basename(video_info["path"]),
                    mime="video/mp4",
                    key=f"download_{message_id}_{idx}"
                )
def display_message_with_media(message, message_id):
    """Mesajı, haritası ve/veya videosu ile göster"""
    if message["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            # Mesaj içeriğini göster
            st.markdown(message["content"])
            
            # Video varsa göster
            if message_id in st.session_state.message_videos:
                video_path = st.session_state.message_videos[message_id]
                if video_path and os.path.exists(video_path):
                    st.markdown("---")
                    col1, col2, col3 = st.columns([1, 3, 1])
                    with col2:
                        st.markdown("### 🎥 Kamera Kaydı")
                        
                        # Video bilgileri
                        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
                        st.info(f"📁 Dosya: {os.path.basename(video_path)} | 📊 Boyut: {file_size_mb:.2f} MB")
                        
                        # Video player
                        try:
                            with open(video_path, 'rb') as video_file:
                                video_bytes = video_file.read()
                                st.video(video_bytes)
                        except Exception as e:
                            st.error(f"Video gösterilemedi: {str(e)}")
                            st.info(f"Video konumu: {video_path}")
            
            # Harita varsa göster
            if message_id in st.session_state.message_maps:
                map_obj = st.session_state.message_maps[message_id]
                if map_obj:
                    st.markdown("---")
                    st.markdown("### 🗺️ Deprem Haritası")
                    with st.container():
                        st_folium(
                            map_obj,
                            width=800,
                            height=400,
                            returned_objects=[],
                            key=f"map_{message_id}"
                        )

def display_chat_history():
    """Display chat history with media."""
    for idx, message in enumerate(st.session_state.messages):
        display_message_with_media(message, idx)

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
    st.title("🤖 HIZIR AI - Multi-Agent System")
    st.markdown("Gemini 2.0 | Phi4 | SmolVLM2")
    st.markdown("---")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Sistem Durumu")
        
        # API Key Status
        api_key_status = "✅ Bağlı" if os.getenv("GOOGLE_API_KEY") else "❌ Eksik"
        st.info(f"Gemini API: {api_key_status}")
        
        # Agent Status
        if st.session_state.get("agent_initialized", False):
            agent_status = st.session_state.agent.get_agent_status()
            
            st.success("✅ Manager Agent (Gemini) Aktif")
            
            if agent_status["sub_agents"]:
                st.markdown("**🤖 Alt Agentlar:**")
                for name, info in agent_status["sub_agents"].items():
                    with st.expander(f"📊 {info['name']}", expanded=False):
                        st.write(f"Durum: {info['status']}")
                        st.write("Yetenekler:")
                        for cap in info['capabilities']:
                            st.write(f"• {cap}")
        
        # Clear chat button
        if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
            st.session_state.messages = []
            st.session_state.message_maps = {}
            st.session_state.message_videos = {}
            st.rerun()
        
        # Quick actions
        st.markdown("---")
        st.header("⚡ Hızlı İşlemler")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📹 Taksim", use_container_width=True):
                st.session_state.quick_action = "Taksim kamerasını kontrol et"
                st.rerun()
        with col2:
            if st.button("🌍 Depremler", use_container_width=True):
                st.session_state.quick_action = "Son depremleri göster"
                st.rerun()
        
        # About
        st.markdown("---")
        st.header("Hakkında")
        st.markdown("""
        **🧠 Multi-Agent Sistem:**
        - **Manager**: Gemini 2.0 Flash
        - **Deprem**: Phi4 + Kandilli
        - **Kamera**: SmolVLM2 + Canlı Yayın
        
        **📊 Özellikler:**
        - Gerçek zamanlı deprem takibi
        - Canlı kamera analizi
        - Video kayıt ve analiz
        - İnteraktif haritalar
        """)
    
    # Main chat interface
    if not st.session_state.get("agent_initialized", False):
        st.error("⚠️ Agent başlatılamadı. Lütfen API anahtarını kontrol edin.")
        return
    
    # Display chat history
    display_chat_history()
    
    # Quick action handler
    if "quick_action" in st.session_state:
        prompt = st.session_state.quick_action
        del st.session_state.quick_action
    else:
        # Chat input
        prompt = st.chat_input("Mesajınızı yazın...")
    
    if prompt:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        
        # Get agent response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Düşünüyorum..."):
                try:
                    # Convert messages to LangChain format
                    langchain_messages = convert_messages_to_langchain()[:-1]
                    
                    # Get response with details
                    result = st.session_state.agent.run_with_details(prompt, langchain_messages)
                    
                    response = result["response"]
                    earthquake_map = result.get("map")
                    video_path = result.get("video")
                    video_paths = result.get("video_paths")
                    # Display response
                    st.markdown(response)
                    
                    # Store message
                    message_idx = len(st.session_state.messages)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Display and store video if exists
                    if video_path and os.path.exists(video_path):
                        st.session_state.message_videos[message_idx] = video_path
                        
                        st.markdown("---")
                        col1, col2, col3 = st.columns([1, 3, 1])
                        with col2:
                            st.markdown("### 🎥 Kamera Kaydı")
                            
                            # Video info
                            file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
                            st.info(f"📁 {os.path.basename(video_path)} | 📊 {file_size_mb:.2f} MB")
                            
                            # Show video
                            try:
                                with open(video_path, 'rb') as video_file:
                                    video_bytes = video_file.read()
                                    st.video(video_bytes)
                                
                                # Download button
                                st.download_button(
                                    label="📥 Videoyu İndir",
                                    data=video_bytes,
                                    file_name=os.path.basename(video_path),
                                    mime="video/mp4",
                                    use_container_width=True
                                )
                            except Exception as e:
                                st.error(f"Video gösterilemedi: {str(e)}")
                    elif video_paths:
                        display_multiple_videos(video_paths, message_idx)
                    # Display and store map if exists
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
                    error_message = f"Üzgünüm, bir hata oluştu: {str(e)}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()