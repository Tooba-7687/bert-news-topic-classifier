"""
BERT News Topic Classifier - Enhanced Version
A Streamlit app for classifying news headlines into multiple categories using BERT.
Features: Batch processing, prediction history, export, file upload, analytics
"""

import streamlit as st
import torch
import json
import logging
import pandas as pd
import io
import csv
from datetime import datetime
from transformers import AutoTokenizer, BertForSequenceClassification
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
import re
from collections import Counter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="BERT News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
MIN_TEXT_LENGTH = 5
MAX_TEXT_LENGTH = 512
CONFIDENCE_THRESHOLD = 0.3
BATCH_SIZE = 10
HISTORY_LIMIT = 50


def initialize_session_state():
    """Initialize session state variables."""
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    if 'device' not in st.session_state:
        st.session_state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if 'model_cache' not in st.session_state:
        st.session_state.model_cache = {}


def preprocess_text(text: str) -> str:
    """
    Preprocess text: clean, normalize, and remove extra whitespace.
    
    Args:
        text: Raw input text
        
    Returns:
        Cleaned and preprocessed text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep alphanumeric and basic punctuation
    text = re.sub(r'[^\w\s.,!?-]', '', text)
    
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def get_device() -> torch.device:
    """Get cached device."""
    return st.session_state.device


def load_labels_from_config(config_path: Path) -> Optional[Dict[int, str]]:
    """Load label mappings from config.json."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
            id2label = config.get('id2label', {})
            return {int(k): v for k, v in id2label.items()}
    except Exception as e:
        logger.error(f"Error loading labels: {e}")
        return None


@st.cache_resource
def load_model() -> Tuple[Optional[BertForSequenceClassification], Optional[AutoTokenizer], Optional[Dict], Optional[str]]:
    """Load the BERT model, tokenizer, and labels with caching."""
    try:
        current_dir = Path(__file__).parent
        model_path = current_dir / "news_classifier_model"
        config_path = model_path / "config.json"
        
        if not model_path.exists():
            error_msg = f"❌ Model directory not found at: {model_path}"
            logger.error(error_msg)
            return None, None, None, error_msg
        
        labels_dict = load_labels_from_config(config_path)
        if not labels_dict:
            error_msg = "❌ Could not load labels from config.json"
            logger.error(error_msg)
            return None, None, None, error_msg
        
        device = get_device()
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = BertForSequenceClassification.from_pretrained(str(model_path))
        model.to(device)
        model.eval()
        
        logger.info("Model loaded successfully!")
        return model, tokenizer, labels_dict, None
        
    except Exception as e:
        error_msg = f"❌ Error loading model: {str(e)}"
        logger.error(error_msg)
        return None, None, None, error_msg


def predict_single(text: str, model, tokenizer, labels_dict: Dict, device) -> Dict[str, Any]:
    """Predict category for a single text."""
    try:
        # Preprocess text
        cleaned_text = preprocess_text(text)
        
        if len(cleaned_text) < MIN_TEXT_LENGTH or len(cleaned_text) > MAX_TEXT_LENGTH:
            return {'error': f'Text must be between {MIN_TEXT_LENGTH} and {MAX_TEXT_LENGTH} characters'}
        
        # Tokenize and predict
        inputs = tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_TEXT_LENGTH
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        probs = torch.softmax(outputs.logits, dim=1).detach().cpu().numpy()[0]
        prediction_id = int(torch.argmax(outputs.logits).item())
        prediction_label = labels_dict.get(prediction_id, "Unknown")
        confidence = float(probs[prediction_id])
        
        # Get all probabilities
        all_scores = {labels_dict[i]: float(probs[i]) for i in sorted(labels_dict.keys())}
        
        return {
            'text': cleaned_text,
            'label': prediction_label,
            'confidence': confidence,
            'all_scores': all_scores,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    
    except Exception as e:
        return {'error': str(e)}


def predict_batch(texts: List[str], model, tokenizer, labels_dict: Dict, device) -> List[Dict]:
    """Predict categories for multiple texts."""
    results = []
    for text in texts:
        result = predict_single(text, model, tokenizer, labels_dict, device)
        results.append(result)
    return results


def export_to_csv(data: List[Dict]) -> str:
    """Export prediction results to CSV."""
    if not data:
        return ""
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow(['Timestamp', 'Text', 'Predicted Category', 'Confidence'])
    
    # Write data
    for item in data:
        if 'error' not in item:
            writer.writerow([
                item['timestamp'],
                item['text'],
                item['label'],
                f"{item['confidence']:.4f}"
            ])
    
    return output.getvalue()


def export_to_json(data: List[Dict]) -> str:
    """Export prediction results to JSON."""
    clean_data = [
        {
            'timestamp': item['timestamp'],
            'text': item['text'],
            'predicted_category': item['label'],
            'confidence': item['confidence'],
            'all_scores': item['all_scores']
        }
        for item in data if 'error' not in item
    ]
    return json.dumps(clean_data, indent=2)


# Initialize session state
initialize_session_state()

# Load model
model, tokenizer, labels_dict, error_msg = load_model()

# Display error if model loading failed
if error_msg:
    st.error(error_msg)
    st.stop()

st.success("✅ Model loaded successfully!")

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **BERT News Classifier** - Advanced version with batch processing,
    history tracking, and export capabilities.
    
    **Features:**
    - Single & batch predictions
    - Prediction history
    - CSV/JSON export
    - File upload support
    - Real-time analytics
    """)
    
    st.markdown("---")
    st.header("⚙️ Settings")
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=CONFIDENCE_THRESHOLD,
        step=0.05
    )
    
    device_info = "🟢 GPU Available" if torch.cuda.is_available() else "🔵 Using CPU"
    st.info(device_info)
    
    st.markdown("---")
    st.header("📊 Statistics")
    if st.session_state.prediction_history:
        total_predictions = len(st.session_state.prediction_history)
        st.metric("Total Predictions", total_predictions)
        
        # Most common prediction
        labels = [p['label'] for p in st.session_state.prediction_history if 'error' not in p]
        if labels:
            most_common = Counter(labels).most_common(1)[0]
            st.metric("Most Predicted", most_common[0], f"{most_common[1]} times")
        
        # Average confidence
        confidences = [p['confidence'] for p in st.session_state.prediction_history if 'error' not in p]
        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            st.metric("Avg Confidence", f"{avg_conf:.2%}")
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No predictions yet. Make predictions to see statistics.")

# Main content
st.title("📰 BERT News Classifier - Enhanced")
st.markdown("### Classify News Headlines with Advanced Features")

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["Single Prediction", "Batch Processing", "History", "Analytics"])

# TAB 1: Single Prediction
with tab1:
    st.subheader("📝 Single Text Classification")
    
    text = st.text_area(
        "Enter News Text",
        height=100,
        placeholder="Paste or type a news headline here...",
        key="single_input"
    )
    
    char_count = len(text)
    st.caption(f"Character count: {char_count}/{MAX_TEXT_LENGTH}")
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        predict_button = st.button("🔍 Predict", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if predict_button:
        if not text.strip():
            st.error("❌ Please enter some text")
        else:
            with st.spinner("🔄 Classifying..."):
                result = predict_single(text, model, tokenizer, labels_dict, get_device())
                
                if 'error' in result:
                    st.error(f"❌ {result['error']}")
                else:
                    # Add to history
                    st.session_state.prediction_history.append(result)
                    if len(st.session_state.prediction_history) > HISTORY_LIMIT:
                        st.session_state.prediction_history.pop(0)
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Predicted Category", result['label'])
                    with col2:
                        st.metric("Confidence", f"{result['confidence']:.2%}")
                    
                    # Show all scores
                    st.subheader("📈 Category Scores")
                    scores = sorted(result['all_scores'].items(), key=lambda x: x[1], reverse=True)
                    
                    for label, score in scores:
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write(f"**{label}**")
                        with col2:
                            st.progress(score, text=f"{score:.2%}")
                    
                    logger.info(f"Prediction: {result['label']} ({result['confidence']:.2%})")


# TAB 2: Batch Processing
with tab2:
    st.subheader("📦 Batch Text Classification")
    
    input_method = st.radio("Choose input method:", ["Text Area", "File Upload"], horizontal=True)
    
    batch_texts = []
    
    if input_method == "Text Area":
        batch_input = st.text_area(
            "Enter multiple texts (one per line)",
            height=150,
            placeholder="Line 1: First news headline\nLine 2: Second news headline\n..."
        )
        batch_texts = [text.strip() for text in batch_input.split('\n') if text.strip()]
    
    else:  # File Upload
        uploaded_file = st.file_uploader("Upload a text file", type=['txt', 'csv'])
        if uploaded_file:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                # Assume first column contains texts
                batch_texts = df.iloc[:, 0].tolist()
            else:
                content = uploaded_file.read().decode('utf-8')
                batch_texts = [text.strip() for text in content.split('\n') if text.strip()]
    
    if batch_texts:
        st.info(f"📊 {len(batch_texts)} texts ready for processing")
        
        if st.button("🚀 Process Batch", type="primary", use_container_width=True):
            with st.spinner(f"Processing {len(batch_texts)} texts..."):
                batch_results = predict_batch(batch_texts, model, tokenizer, labels_dict, get_device())
                
                # Add to history
                st.session_state.prediction_history.extend(batch_results)
                if len(st.session_state.prediction_history) > HISTORY_LIMIT:
                    st.session_state.prediction_history = st.session_state.prediction_history[-HISTORY_LIMIT:]
                
                # Display results
                successful = [r for r in batch_results if 'error' not in r]
                failed = [r for r in batch_results if 'error' in r]
                
                if successful:
                    st.success(f"✅ Successfully processed {len(successful)} texts")
                    
                    # Create DataFrame for results
                    df_results = pd.DataFrame([
                        {
                            'Text': r['text'],
                            'Category': r['label'],
                            'Confidence': f"{r['confidence']:.2%}"
                        }
                        for r in successful
                    ])
                    
                    st.dataframe(df_results, use_container_width=True)
                    
                    # Export options
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        csv_data = export_to_csv(successful)
                        st.download_button(
                            "📥 Download CSV",
                            csv_data,
                            "predictions.csv",
                            "text/csv"
                        )
                    
                    with col2:
                        json_data = export_to_json(successful)
                        st.download_button(
                            "📥 Download JSON",
                            json_data,
                            "predictions.json",
                            "application/json"
                        )
                
                if failed:
                    st.warning(f"⚠️ {len(failed)} texts failed to process")
                    for i, result in enumerate(failed):
                        st.write(f"Error {i+1}: {result['error']}")


# TAB 3: History
with tab3:
    st.subheader("📜 Prediction History")
    
    if st.session_state.prediction_history:
        # Filter successful predictions
        successful_predictions = [p for p in st.session_state.prediction_history if 'error' not in p]
        
        if successful_predictions:
            # Create DataFrame
            df_history = pd.DataFrame([
                {
                    'Timestamp': p['timestamp'],
                    'Text': p['text'][:50] + '...' if len(p['text']) > 50 else p['text'],
                    'Category': p['label'],
                    'Confidence': f"{p['confidence']:.2%}"
                }
                for p in successful_predictions
            ])
            
            st.dataframe(df_history, use_container_width=True)
            
            # Export history
            col1, col2, col3 = st.columns(3)
            
            with col1:
                csv_export = export_to_csv(successful_predictions)
                st.download_button(
                    "📥 Export as CSV",
                    csv_export,
                    "history.csv",
                    "text/csv"
                )
            
            with col2:
                json_export = export_to_json(successful_predictions)
                st.download_button(
                    "📥 Export as JSON",
                    json_export,
                    "history.json",
                    "application/json"
                )
            
            with col3:
                if st.button("🗑️ Clear All History"):
                    st.session_state.prediction_history = []
                    st.rerun()
    else:
        st.info("No prediction history yet. Make predictions to see history.")


# TAB 4: Analytics
with tab4:
    st.subheader("📊 Analytics Dashboard")
    
    if st.session_state.prediction_history:
        successful = [p for p in st.session_state.prediction_history if 'error' not in p]
        
        if successful:
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Predictions", len(successful))
            
            with col2:
                avg_conf = sum(p['confidence'] for p in successful) / len(successful)
                st.metric("Avg Confidence", f"{avg_conf:.2%}")
            
            with col3:
                max_conf = max(p['confidence'] for p in successful)
                st.metric("Max Confidence", f"{max_conf:.2%}")
            
            with col4:
                min_conf = min(p['confidence'] for p in successful)
                st.metric("Min Confidence", f"{min_conf:.2%}")
            
            # Category distribution
            st.subheader("📈 Category Distribution")
            category_counts = Counter([p['label'] for p in successful])
            df_categories = pd.DataFrame(
                list(category_counts.items()),
                columns=['Category', 'Count']
            ).sort_values('Count', ascending=False)
            
            st.bar_chart(df_categories.set_index('Category'))
            
            # Confidence distribution
            st.subheader("📊 Confidence Distribution")
            confidences = [p['confidence'] for p in successful]
            df_conf = pd.DataFrame({'Confidence': confidences})
            st.histogram(df_conf['Confidence'], bins=20)
            
            # Detailed stats table
            st.subheader("📋 Category Statistics")
            stats = []
            for category in sorted(set(p['label'] for p in successful)):
                cat_predictions = [p['confidence'] for p in successful if p['label'] == category]
                stats.append({
                    'Category': category,
                    'Count': len(cat_predictions),
                    'Avg Confidence': f"{sum(cat_predictions) / len(cat_predictions):.2%}",
                    'Min Confidence': f"{min(cat_predictions):.2%}",
                    'Max Confidence': f"{max(cat_predictions):.2%}"
                })
            
            st.dataframe(pd.DataFrame(stats), use_container_width=True)
    else:
        st.info("No predictions yet. Make predictions to see analytics.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><small>✨ Enhanced BERT News Topic Classifier | Features: Batch Processing, History, Export, Analytics</small></p>
    <p><small>Built with ❤️ using Streamlit, PyTorch, and Hugging Face Transformers</small></p>
</div>
""", unsafe_allow_html=True)
