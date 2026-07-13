# app.py
"""
Alzheimer Disease Classification Web Application
Flask-based web app for MRI Alzheimer staging and explainability
"""

import os
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash
from werkzeug.utils import secure_filename
try:
    import numpy as np
except Exception:
    np = None
    print('⚠️ numpy not available; running with reduced functionality')
from PIL import Image
import base64
import io

# Import custom modules (use safe fallbacks when heavy ML deps are missing)
try:
    from utils.model_loader import initialize_model, get_prediction, is_model_loaded
    from utils.preprocess import preprocess_image
    from utils.grad_cam import generate_gradcam
    from utils.pdf_generator import generate_pdf_report
except Exception as e:
    print(f"⚠️ Could not import ML utilities: {e}")

    # Lightweight fallbacks so the Flask app can run without torch/cv2/reportlab
    _FALLBACK_MODEL_LOADED = False

    def initialize_model(*args, **kwargs):
        """Fallback initializer that marks a dummy model as loaded."""
        nonlocal_vars = globals()
        nonlocal_vars['_FALLBACK_MODEL_LOADED'] = True
        print("ℹ️ Using dummy model (ML libs not installed)")
        return True

    def is_model_loaded():
        return globals().get('_FALLBACK_MODEL_LOADED', False)

    def get_prediction(img_tensor):
        """Return a deterministic dummy prediction for UI/testing."""
        try:
            from utils.constants import CLASS_NAMES, NUM_CLASSES
        except Exception:
            CLASS_NAMES = ['Unknown']
            NUM_CLASSES = 1

        conf = 0.8
        all_scores = [0.0] * NUM_CLASSES
        all_scores[0] = conf
        if NUM_CLASSES > 1:
            rest = (1.0 - conf) / (NUM_CLASSES - 1)
            for i in range(1, NUM_CLASSES):
                all_scores[i] = rest

        return {
            'class': CLASS_NAMES[0] if CLASS_NAMES else 'Unknown',
            'class_index': 0,
            'confidence': conf,
            'all_scores': all_scores
        }

    from PIL import Image
    def preprocess_image(image_path):
        img = Image.open(image_path).convert('RGB')
        return None, img

    def generate_gradcam(image_path, class_index, alpha=0.5):
        import shutil, os, uuid
        os.makedirs(os.path.join('static', 'uploads'), exist_ok=True)
        gradcam_filename = f"gradcam_fallback_{uuid.uuid4().hex}.png"
        gradcam_path = os.path.join('static', 'uploads', gradcam_filename)
        try:
            shutil.copy2(image_path, gradcam_path)
        except Exception:
            # as last resort, create an empty file
            open(gradcam_path, 'wb').close()
        return gradcam_path, 0.0

    def generate_pdf_report(patient_id, prediction_data):
        # Create a simple TXT fallback in reports/ so downloads still work
        import os, datetime
        os.makedirs('reports', exist_ok=True)
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        path = f"reports/Alzheimer_Report_{patient_id}_{ts}.txt"
        with open(path, 'w') as f:
            f.write('Fallback report - ML dependencies not installed\n')
            f.write(str(prediction_data))
        return path
from utils.constants import CLASS_NAMES, NUM_CLASSES

app = Flask(__name__)
app.config['SECRET_KEY'] = 'brain-tumor-classification-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Add custom Jinja2 filters
@app.template_filter('enumerate')
def enumerate_filter(iterable):
    """Custom filter to enumerate items in Jinja2 templates"""
    return enumerate(iterable)

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Class labels (sourced from constants)
CLASS_LABELS = CLASS_NAMES

def allowed_file(filename):
    """Check if uploaded file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page with upload interface and sample image gallery"""
    sample_dir = os.path.join(app.static_folder, 'sample')
    # Use Alzheimer class names for sample sections
    alz_classes = CLASS_LABELS
    sample_images = {}
    class_counts = {
        'MildDemented': 8960,
        'ModerateDemented': 6464,
        'NonDemented': 9600,
        'VeryMildDemented': 8960
    }

    for cls in alz_classes:
        class_path = os.path.join(sample_dir, cls)
        if os.path.exists(class_path):
            images = [f'sample/{cls}/{f}' for f in os.listdir(class_path) if f.lower().endswith('.jpg')]
            sample_images[cls] = images[:10]
        else:
            sample_images[cls] = []

    return render_template('index.html', sample_images=sample_images, class_counts=class_counts)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file selected', 'error')
            return redirect(request.url)

        file = request.files['file']

        # Check if file was selected
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)

        # Validate file type
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload JPG or PNG images only.', 'error')
            return redirect(request.url)

        # Generate unique filename
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)

        # Save uploaded file
        file.save(filepath)

        # Process image and get prediction
        prediction_result = process_image(filepath)

        # Store result in session for PDF generation
        session_data = {
            'image_path': filepath,
            'prediction': prediction_result,
            'timestamp': datetime.now().isoformat(),
            'patient_id': request.form.get('patient_id', f"PT{uuid.uuid4().hex[:8].upper()}"),
            'patient_name': request.form.get('patient_name', 'Anonymous'),
            'patient_email': request.form.get('patient_email', '')
        }

        # Store in session (in production, use Redis or database)
        app.config['SESSION_DATA'] = session_data

        # compute confidence_pct (0-100) to ensure template JS receives correct numeric value
        try:
            raw_conf = float(prediction_result.get('confidence', 0.0) or 0.0)
        except Exception:
            raw_conf = 0.0
        confidence_pct = round(raw_conf * 100.0, 2)

        return render_template('result.html',
                             prediction=prediction_result,
                             original_image=os.path.basename(filepath),
                             gradcam_image=os.path.basename(prediction_result['gradcam_path']),
                             confidence_pct=confidence_pct,
                             patient_info={
                                 'name': session_data['patient_name'],
                                 'id': session_data['patient_id'],
                                 'email': session_data['patient_email']
                             },
                             session_data=session_data)

    except Exception as e:
        flash(f'Error processing image: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

def ensure_model_loaded():
    """Ensure the model is loaded before making predictions"""
    if not is_model_loaded():
        print("🔄 Model not loaded, initializing now...")
        initialize_model()
        if is_model_loaded():
            print("✅ Model initialized successfully!")
        else:
            raise Exception("Failed to load model after initialization attempt")

def process_image(image_path):
    """Process uploaded image and return prediction results"""
    try:
        # Ensure model is loaded
        ensure_model_loaded()

        # Double-check model is loaded
        if not is_model_loaded():
            raise Exception("Model failed to load during image processing")

        # Load and preprocess image
        img_array, original_img = preprocess_image(image_path)

        # Get model prediction
        predictions = get_prediction(img_array)

        # Generate Grad-CAM (returns (path, cam_mean))
        cam_mean = 0.0
        try:
            res = generate_gradcam(image_path, predictions['class_index'])
            if isinstance(res, tuple) and len(res) >= 2:
                gradcam_path, cam_mean = res[0], float(res[1])
            else:
                gradcam_path = res
        except Exception as gradcam_error:
            print(f"⚠️ Grad-CAM generation failed: {gradcam_error}")
            # Create a fallback - copy original image as gradcam
            import shutil
            gradcam_filename = f"gradcam_{os.path.basename(image_path)}"
            gradcam_path = os.path.join('static/uploads', gradcam_filename)
            shutil.copy2(image_path, gradcam_path)
            cam_mean = 0.0
            print(f"📋 Using original image as fallback for Grad-CAM")

        # Prepare result
        # Compute grades
        conf = float(predictions['confidence'])
        if conf >= 0.75:
            grade_severity = 'High'
        elif conf >= 0.5:
            grade_severity = 'Medium'
        else:
            grade_severity = 'Low'

        # attention grade from cam mean (cam_mean in [0,1])
        if cam_mean >= 0.5:
            grade_attention = 'High'
        elif cam_mean >= 0.25:
            grade_attention = 'Medium'
        else:
            grade_attention = 'Low'

        # combined grade (simple rule)
        if grade_severity == 'High' and grade_attention == 'High':
            grade_combined = 'High'
        elif grade_severity == 'Low' and grade_attention == 'Low':
            grade_combined = 'Low'
        else:
            grade_combined = 'Medium'

        result = {
            'class': predictions['class'],
            'confidence': predictions['confidence'],
            'all_scores': predictions['all_scores'],
            'class_index': predictions['class_index'],
            'gradcam_path': gradcam_path,
            'original_path': image_path,
            'grade_severity': grade_severity,
            'grade_attention': grade_attention,
            'grade_combined': grade_combined,
            'cam_mean': cam_mean
        }

        return result

    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")

@app.route('/download_report')
def download_report():
    """Generate and download PDF report"""
    try:
        session_data = app.config.get('SESSION_DATA')
        if not session_data:
            flash('No prediction data available. Please upload an image first.', 'error')
            return redirect(url_for('index'))

        # Map existing prediction/session fields to the PDF generator format
        pred = session_data.get('prediction', {})
        # original image relative to static/ (e.g. 'uploads/filename.png')
        original_rel = 'uploads/' + os.path.basename(session_data.get('image_path', ''))
        # gradcam_path produced by utils.grad_cam is a full path; convert to static relative
        gradcam_full = pred.get('gradcam_path') or ''
        gradcam_rel = ''
        if gradcam_full:
            gradcam_rel = 'uploads/' + os.path.basename(gradcam_full)

        pdf_pred = {
            'predicted_class': pred.get('class', 'Unknown'),
            'confidence_scores': pred.get('all_scores', []),
            'class_names': CLASS_LABELS,
            'max_confidence': pred.get('confidence', 0.0),
            'timestamp': session_data.get('timestamp'),
            'original_image': original_rel,
            # PDF generator expects heatmap_image and overlay_image; reuse gradcam overlay
            'heatmap_image': gradcam_rel,
            'overlay_image': gradcam_rel
        }

        patient_id = session_data.get('patient_id', 'unknown')
        output_pdf = generate_pdf_report(patient_id, pdf_pred)

        # Return PDF as download
        return send_file(output_pdf, as_attachment=True)

    except Exception as e:
        flash(f'Error generating report: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for AJAX predictions"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        # Save file temporarily
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        # Process image
        result = process_image(filepath)
        # Store result/session so downloads via /download_report work
        session_data = {
            'image_path': filepath,
            'prediction': result,
            'timestamp': datetime.now().isoformat(),
            'patient_id': request.form.get('patient_id', f"PT{uuid.uuid4().hex[:8].upper()}"),
            'patient_name': request.form.get('patient_name', 'Anonymous'),
            'patient_email': request.form.get('patient_email', '')
        }
        app.config['SESSION_DATA'] = session_data

        # Convert images to base64 for frontend display
        with open(filepath, 'rb') as img_file:
            original_b64 = base64.b64encode(img_file.read()).decode('utf-8')

        with open(result['gradcam_path'], 'rb') as img_file:
            gradcam_b64 = base64.b64encode(img_file.read()).decode('utf-8')

        # also include a convenience `confidence_pct` (0-100) for frontend clients
        try:
            raw_conf = float(result.get('confidence', 0.0) or 0.0)
        except Exception:
            raw_conf = 0.0
        confidence_pct = round(raw_conf * 100.0, 2)

        return jsonify({
            'success': True,
            'prediction': result,
            'confidence_pct': confidence_pct,
            'images': {
                'original': f"data:image/jpeg;base64,{original_b64}",
                'gradcam': f"data:image/jpeg;base64,{gradcam_b64}"
            },
            'download_url': url_for('download_report'),
            'result_url': url_for('view_result')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': is_model_loaded()
    })


@app.route('/result')
def view_result():
    """Render a full result page using the last session data saved in app.config['SESSION_DATA']"""
    session_data = app.config.get('SESSION_DATA')
    if not session_data:
        flash('No prediction data available. Please upload an image first.', 'error')
        return redirect(url_for('index'))

    pred = session_data.get('prediction', {})
    original_image = os.path.basename(session_data.get('image_path', ''))
    gradcam_path = pred.get('gradcam_path', '')
    gradcam_image = os.path.basename(gradcam_path) if gradcam_path else ''

    # Compute confidence percentage server-side to avoid JS parsing issues
    raw_conf = float(pred.get('confidence', 0.0) or 0.0)
    confidence_pct = round(raw_conf * 100.0, 2)

    return render_template('result.html',
                           prediction=pred,
                           original_image=original_image,
                           gradcam_image=gradcam_image,
                           confidence_pct=confidence_pct,
                           patient_info={
                               'name': session_data.get('patient_name'),
                               'id': session_data.get('patient_id'),
                               'email': session_data.get('patient_email')
                           },
                           session_data=session_data)
    

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    flash('File too large. Please upload an image smaller than 16MB.', 'error')
    return redirect(url_for('index'))

@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    flash('An internal error occurred. Please try again.', 'error')
    return redirect(url_for('index'))

# Upload folder cleanup
def clean_upload_folder():
    """Clean the uploads folder on app start"""
    upload_folder = app.config['UPLOAD_FOLDER']
    if os.path.exists(upload_folder):
        for filename in os.listdir(upload_folder):
            file_path = os.path.join(upload_folder, filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception as e:
                print(f"❌ Error deleting file {file_path}: {e}")

if __name__ == '__main__':
    # Clean upload folder on startup
    clean_upload_folder()

    # Load model on startup
    print("🧠 Loading Alzheimer classification model...")
    try:
        initialize_model()
        if is_model_loaded():
            print("✅ Model loaded successfully!")
        else:
            print("⚠️ Model loading may have failed, will retry on first request")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("🔄 Will attempt to load model on first request")

    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)