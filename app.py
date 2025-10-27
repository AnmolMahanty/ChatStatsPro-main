# Libraries
import streamlit as st
import sys

from custom_modules import func_use_extract_data as func
from custom_modules import func_analysis as analysis
from custom_modules import func_ml as ml

# Page Configuration
st.set_page_config(
    page_title="ChatStatsPro",
    page_icon="📊",
    layout="wide"
)

# Main Title
st.title("📊 ChatStatsPro")
st.markdown("Analyze your WhatsApp Chat using the exported text file 📁")

# Sidebar Setup

st.sidebar.title("📈 WhatsApp Chat Analyzer")
st.sidebar.markdown("Upload and analyze your WhatsApp chat data")

# Author Information
st.sidebar.markdown(
    '<b>Anmol Mahanty</b> '
    
    , 
    unsafe_allow_html=True
)

# Instructions
with st.sidebar.expander("📱 How to export WhatsApp chat"):
    st.markdown("""
    **Follow these steps:**
    1. Open the individual or group chat
    2. Tap options > More > Export chat
    3. Choose export **without media**
    """)

# File Upload Section
st.sidebar.markdown("### 📂 Upload Chat File")
date_format = st.sidebar.selectbox(
    'Select date format of your file:',
    ('mm/dd/yyyy', 'mm/dd/yy', 'dd/mm/yyyy', 'dd/mm/yy', 'yyyy/mm/dd', 'yy/mm/dd'),
    key='date_format'
)
filename = st.sidebar.file_uploader("Choose a txt file", type=["txt"])
st.sidebar.info("🔒 Your data is not stored and remains private")

# Main Application Logic
if filename is not None:
    @st.cache_data
    def load_data():
        """Load and process WhatsApp chat data"""
        try:
            content = filename.read().decode('utf-8')
            file_contents = content.splitlines()
            return func.read_data(file_contents, date_format)
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            return None

    # Load data
    data = load_data()
    
    if data is None or data.empty:
        st.error("⚠️ No valid data found. Please check your file and date format.")
    else:
        # Display raw data option
        with st.expander("🔍 View Raw Data", expanded=False):
            st.dataframe(data, use_container_width=True)
        # Member Selection
        st.sidebar.markdown("### 👥 Select Member to Analyze")
        names = analysis.authors_name(data)
        names.insert(0, 'All Members')  # Put 'All' at the beginning
        member = st.sidebar.selectbox("Choose a member:", names)
        
        # Analysis Display
        show_analysis = st.sidebar.checkbox("📊 Show Analysis", True)
        show_topic_modeling = st.sidebar.checkbox("🤖 Show Topic Modeling (ML)", False)
        
        if show_analysis:
            try:
                if member == "All Members":
                    # Overall Group Analysis
                    st.header("📊 Group Analysis - All Members")
                    
                    # Basic Stats
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("📈 Statistics")
                        st.markdown(analysis.stats(data))
                    
                    with col2:
                        st.subheader("😊 Top 10 Emojis")
                        emoji = analysis.popular_emoji(data)
                        for i, (emoji_char, count) in enumerate(emoji[:10], 1):
                            st.write(f"{i}. {emoji_char} : {count}")
                    
                    # Visualizations
                    st.subheader("📊 Emoji Distribution")
                    st.plotly_chart(analysis.visualize_emoji(data), use_container_width=True)
                    
                    st.subheader("☁️ Word Cloud")
                    st.caption("Larger words indicate more frequent usage")
                    st.pyplot(analysis.word_cloud(data))
                    
                    st.subheader("📅 Most Active Dates")
                    st.pyplot(analysis.active_date(data))
                    
                    st.subheader("🕐 Most Active Times")
                    st.pyplot(analysis.active_time(data))
                    
                    st.subheader("📊 Message Distribution")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Day-wise Messages**")
                        st.plotly_chart(analysis.day_wise_count(data), use_container_width=True)
                    
                    with col2:
                        st.write("**Messages Over Time**")
                        st.plotly_chart(analysis.num_messages(data), use_container_width=True)
                    
                    st.subheader("💬 Chatter Analysis")
                    st.plotly_chart(analysis.chatter(data), use_container_width=True)

                else:
                    # Individual Member Analysis
                    member_data = data[data['Author'] == member]
                    
                    if member_data.empty:
                        st.warning(f"⚠️ No messages found for {member}")
                    else:
                        st.header(f"👤 Individual Analysis - {member}")
                        
                        # Basic Stats
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("📈 Statistics")
                            st.markdown(analysis.stats(member_data))
                        
                        with col2:
                            st.subheader("😊 Top 10 Emojis")
                            emoji = analysis.popular_emoji(member_data)
                            for i, (emoji_char, count) in enumerate(emoji[:10], 1):
                                st.write(f"{i}. {emoji_char} : {count}")
                        
                        # Visualizations
                        st.subheader("📊 Emoji Distribution")
                        st.plotly_chart(analysis.visualize_emoji(member_data), use_container_width=True)
                        
                        st.subheader("☁️ Word Cloud")
                        st.caption(f"Words frequently used by {member}")
                        st.pyplot(analysis.word_cloud(member_data))
                        
                        st.subheader(f"📅 {member}'s Most Active Dates")
                        st.pyplot(analysis.active_date(member_data))
                        
                        st.subheader(f"🕐 When {member} is Most Active")
                        st.pyplot(analysis.active_time(member_data))
                        
                        st.subheader("📊 Message Patterns")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Day-wise Messages**")
                            st.plotly_chart(analysis.day_wise_count(member_data), use_container_width=True)
                        
                        with col2:
                            st.write("**Messages Over Time**")
                            st.plotly_chart(analysis.num_messages(member_data), use_container_width=True)

            except Exception as e:
                st.error(f"❌ Error generating visualizations: {str(e)}")
                st.info("💡 Try selecting a different member or check your data format")
        
        # Topic Modeling Section
        if show_topic_modeling:
            st.markdown("---")
            st.header("🤖 Topic Modeling with LDA (Machine Learning)")
            st.markdown("Discover the main topics of conversation using Latent Dirichlet Allocation")
            
            try:
                # Select data based on member selection
                if member == "All Members":
                    modeling_data = data
                    st.info(f"📊 Analyzing topics from all members ({len(modeling_data)} messages)")
                else:
                    modeling_data = data[data['Author'] == member]
                    st.info(f"📊 Analyzing topics from {member}'s messages ({len(modeling_data)} messages)")
                
                # Check if there are enough messages
                if len(modeling_data) < 10:
                    st.warning("⚠️ Not enough messages for topic modeling. Need at least 10 messages.")
                else:
                    # User controls
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        num_topics = st.slider(
                            "Number of topics to discover:",
                            min_value=2,
                            max_value=min(10, len(modeling_data) // 5),
                            value=min(5, len(modeling_data) // 5),
                            help="Select how many topics you want to discover from the conversations"
                        )
                    
                    with col2:
                        passes = st.number_input(
                            "Training passes:",
                            min_value=5,
                            max_value=50,
                            value=15,
                            help="More passes = better quality but slower"
                        )
                    
                    # Run analysis button
                    if st.button("🚀 Discover Topics", type="primary"):
                        with st.spinner("🔄 Processing messages and training LDA model... This may take a moment."):
                            try:
                                # Preprocess text
                                messages = modeling_data['Message'].dropna()
                                processed_texts = ml.preprocess_text(messages)
                                
                                if len(processed_texts) < num_topics:
                                    st.error(f"❌ Only {len(processed_texts)} valid messages after preprocessing. "
                                           f"Need at least {num_topics} for {num_topics} topics. "
                                           f"Try reducing the number of topics.")
                                else:
                                    # Perform LDA
                                    topics_dict, lda_model, vectorizer, doc_topic_matrix = ml.perform_lda_topic_modeling(
                                        processed_texts,
                                        num_topics=num_topics,
                                        passes=passes
                                    )
                                    
                                    # Display results
                                    st.success(f"✅ Successfully discovered {num_topics} topics!")
                                    
                                    # Topic details
                                    st.subheader("📋 Discovered Topics")
                                    st.markdown("Each topic is represented by its most relevant words with probability scores:")
                                    
                                    formatted_topics = ml.format_topics_for_display(topics_dict)
                                    st.markdown(formatted_topics)
                                    
                                    # Topic distribution statistics
                                    st.subheader("📊 Topic Distribution Statistics")
                                    topic_stats = ml.get_topic_distribution(lda_model, doc_topic_matrix)
                                    st.dataframe(topic_stats, use_container_width=True)
                                    
                                    # Top words summary
                                    st.subheader("🔑 Key Words per Topic")
                                    top_words = ml.get_top_words_per_topic(topics_dict, top_n=5)
                                    
                                    cols = st.columns(min(3, num_topics))
                                    for idx, (topic_name, words) in enumerate(top_words.items()):
                                        with cols[idx % 3]:
                                            st.metric(
                                                label=topic_name,
                                                value="",
                                                delta=", ".join(words)
                                            )
                                    
                                    # Additional insights
                                    with st.expander("ℹ️ How to interpret these results"):
                                        st.markdown("""
                                        **Understanding Topic Modeling:**
                                        - Each topic is a collection of words that frequently appear together
                                        - The numbers in parentheses show how strongly each word relates to that topic
                                        - Higher probabilities mean the word is more representative of the topic
                                        - Topics help identify the main themes of your conversations
                                        
                                        **Tips:**
                                        - If topics seem unclear, try adjusting the number of topics
                                        - More training passes generally improve quality but take longer
                                        - Look for clusters of related words to understand the topic theme
                                        """)
                                    
                                    # Model details
                                    with st.expander("🔧 Model Details"):
                                        st.write(f"**Preprocessed Documents:** {len(processed_texts)}")
                                        st.write(f"**Vocabulary Size:** {len(vectorizer.get_feature_names_out())}")
                                        st.write(f"**Number of Topics:** {num_topics}")
                                        st.write(f"**Training Iterations:** {passes * 10}")
                                        st.write(f"**Model Perplexity:** {lda_model.perplexity(vectorizer.transform([' '.join(tokens) for tokens in processed_texts])):.4f}")
                            
                            except Exception as e:
                                st.error(f"❌ Error during topic modeling: {str(e)}")
                                st.info("💡 Try reducing the number of topics or ensure there are enough meaningful messages.")
            
            except Exception as e:
                st.error(f"❌ Error setting up topic modeling: {str(e)}")
                
else:
    # No file uploaded
    st.info("📂 Please upload a WhatsApp chat file to begin analysis")
    
    # Sample instructions
    with st.expander("📋 Sample Analysis Preview", expanded=True):
        st.markdown("""
        **What you'll get after uploading your chat file:**
        - 📊 Message statistics and emoji usage
        - ☁️ Word clouds showing frequently used words
        - 📅 Most active dates and times
        - 👥 Individual member analysis
        - 📈 Message trends over time
        """)

# Footer
st.sidebar.markdown("---")
