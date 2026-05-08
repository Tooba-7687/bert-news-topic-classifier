"""
BERT News Topic Classifier
A Streamlit app for classifying news headlines into multiple categories using BERT.
"""

import streamlit as st
import torch
import json
import logging
from transformers import AutoTokenizer, BertForSequenceClassification
from pathlib import Path
from typing import Tuple, List, Optional, Dict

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


def get_device() -> torch.device:
    """
    Determine the device to use (GPU if available, otherwise CPU).
    
    Returns:
        torch.device: The device to use for model inference.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    return device


def load_labels_from_config(config_path: Path) -> Optional[Dict[int, str]]:
    """
    Load label mappings from config.json.
    
    Args:
        config_path: Path to the config.json file.
        
    Returns:
        Dictionary mapping label IDs to label names, or None if loading fails.
    """
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
            id2label = config.get('id2label', {})
            # Convert string keys to integers
            return {int(k): v for k, v in id2label.items()}
    except Exception as e:
        logger.error(f"Error loading labels from config: {e}")
        return None


# Load model with caching
@st.cache_resource
def load_model() -> Tuple[Optional[BertForSequenceClassification], Optional[AutoTokenizer], Optional[Dict], Optional[str]]:
    """
    Load the BERT model, tokenizer, and labels with caching.
    
    Returns:
        Tuple containing (model, tokenizer, labels_dict, error_message)
    """
    try:
        # Get absolute path
        current_dir = Path(__file__).parent
        model_path = current_dir / "news_classifier_model"
        config_path = model_path / "config.json"
        
        # Validate model directory exists
        if not model_path.exists():
            error_msg = f"❌ Model directory not found at: {model_path}"
            logger.error(error_msg)
            return None, None, None, error_msg
        
        # Load labels from config
        labels_dict = load_labels_from_config(config_path)
        if not labels_dict:
            error_msg = "❌ Could not load labels from config.json"
            logger.error(error_msg)
            return None, None, None, error_msg
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = BertForSequenceClassification.from_pretrained(str(model_path))
        
        # Move model to appropriate device
        device = get_device()
        model.to(device)
        model.eval()  # Set to evaluation mode
        
        logger.info("Model loaded successfully!")
        return model, tokenizer, labels_dict, None
        
    except Exception as e:
        error_msg = f"❌ Error loading model: {str(e)}"
        logger.error(error_msg)
        return None, None, None, error_msg


# Load model
model, tokenizer, labels_dict, error_msg = load_model()

# Display error if model loading failed
if error_msg:
    st.error(error_msg)
else:
    st.success("✅ Model loaded successfully!")

# Sidebar for info
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app uses a BERT model to classify news headlines into categories.
    
    **How to use:**
    1. Enter a news headline or text
    2. Click 'Predict Category'
    3. View the classification and confidence scores
    
    **Model Info:**
    - Architecture: BERT (Base)
    - Task: Multi-class Classification
    - Categories: 4 different news topics
    """)
    
    st.markdown("---")
    st.header("⚙️ Settings")
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=CONFIDENCE_THRESHOLD,
        step=0.05,
        help="Only show predictions above this confidence threshold"
    )
    
    device_info = "🟢 GPU Available" if torch.cuda.is_available() else "🔵 Using CPU"
    st.info(device_info)


# Main content
st.title("📰 BERT News Classifier")
st.markdown("### Classify News Headlines with BERT")

# Input section
st.subheader("📝 Input Text")
text = st.text_area(
    "Enter News Text",
    height=100,
    placeholder="Paste or type a news headline here...",
    help="Enter the text you want to classify (5-512 characters)"
)

# Display character count
char_count = len(text)
st.caption(f"Character count: {char_count}/{MAX_TEXT_LENGTH}")

# Prediction logic
col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    predict_button = st.button("🔍 Predict Category", type="primary", use_container_width=True)

with col2:
    clear_button = st.button("🗑️ Clear", use_container_width=True)

if clear_button:
    st.rerun()

# Validate and predict
if predict_button:
    # Input validation
    if not text.strip():
        st.error("❌ Please enter some text to classify.")
    elif len(text.strip()) < MIN_TEXT_LENGTH:
        st.error(f"❌ Text too short. Minimum {MIN_TEXT_LENGTH} characters required.")
    elif len(text.strip()) > MAX_TEXT_LENGTH:
        st.error(f"❌ Text too long. Maximum {MAX_TEXT_LENGTH} characters allowed.")
    elif model is None or tokenizer is None or labels_dict is None:
        st.error("❌ Model not loaded. Please check the model directory.")
    else:
        try:
            with st.spinner("🔄 Classifying..."):
                device = get_device()
                
                # Tokenize input
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=MAX_TEXT_LENGTH
                )
                
                # Move inputs to device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Get model prediction
                with torch.no_grad():
                    outputs = model(**inputs)
                
                # Calculate probabilities
                probs = torch.softmax(outputs.logits, dim=1).detach().cpu().numpy()[0]
                prediction_id = int(torch.argmax(outputs.logits).item())
                prediction_label = labels_dict.get(prediction_id, "Unknown")
                prediction_confidence = float(probs[prediction_id])
                
                # Display result
                st.subheader("📊 Prediction Result")
                
                # Main prediction card
                col_pred, col_conf = st.columns(2)
                with col_pred:
                    st.metric("Predicted Category", prediction_label)
                with col_conf:
                    st.metric("Confidence", f"{prediction_confidence:.2%}")
                
                # Confidence scores with filtering
                st.subheader("📈 Confidence Scores for All Categories")
                
                # Filter and sort scores
                filtered_scores = []
                for label_id in sorted(labels_dict.keys()):
                    label_name = labels_dict[label_id]
                    score = float(probs[label_id])
                    if score >= confidence_threshold:
                        filtered_scores.append((label_name, score))
                
                # Display scores
                if filtered_scores:
                    # Sort by score descending
                    filtered_scores.sort(key=lambda x: x[1], reverse=True)
                    
                    for label_name, score in filtered_scores:
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write(f"**{label_name}**")
                        with col2:
                            st.progress(score, text=f"{score:.2%}")
                else:
                    st.info(f"ℹ️ No predictions above {confidence_threshold:.0%} threshold.")
                
                # Detailed metrics
                with st.expander("📋 Detailed Metrics"):
                    st.write("All category scores:")
                    for label_id in sorted(labels_dict.keys()):
                        label_name = labels_dict[label_id]
                        score = float(probs[label_id])
                        st.write(f"- {label_name}: {score:.4f} ({score:.2%})")
            
            logger.info(f"Prediction: {prediction_label} (confidence: {prediction_confidence:.2%})")
            
        except Exception as e:
            st.error(f"❌ Error during prediction: {str(e)}")
            logger.error(f"Prediction error: {e}", exc_info=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><small>Built with using Streamlit, PyTorch, and Hugging Face Transformers</small></p>
    <p><small>BERT News Topic Classifier | Made for AI/ML Learning</small></p>
</div>
""", unsafe_allow_html=True)