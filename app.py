from flask import Flask, request, jsonify, render_template  # import Flask: buat web app, request: nerimo input, jsonify: balikin JSON, render_template: nampilin HTML
import joblib  # buat load/save model ML (joblib cepet buat model)
import pickle  # alternatif buat nyimpen/eload objek Python (contoh: vectorizer)
import re  # regex, gunonyo bersihin teks (hapus url, angka, simbol)
import numpy as np  # numpy buat ngolah array / vektor
from nltk.tokenize import word_tokenize  # buat mecah kalimat jadi kata (token)
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory  # stemmer Bahasa Indonesia
import nltk  # library NLP, dipake buat cek/donwload resource
import os  # buat operasi filesystem / path
from sklearn.feature_extraction.text import TfidfVectorizer  # ubah teks jadi fitur angka (TF-IDF)
from sklearn.naive_bayes import MultinomialNB  # model Naive Bayes buat klasifikasi teks
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # metrik evaluasi model
import pandas as pd  # pandas buat olah data tabel
from io import StringIO  # baca string kaya file (kadang kepake buat testing)

app = Flask(__name__)  # inisialisasi Flask app — inti server webnyo

# Konfigurasi path
MODEL_PATH = r"C:\Project\Google Play\models"  # path tempat nyimpen / muat model
DATA_PATH = r"C:\Project\Google Play\data"  # path data (kalo ado file CSV dsb)

# Pastikan NLTK data sudah didownload
try:
    nltk.data.find('tokenizers/punkt')  # cek apakah punkt udah ada
except LookupError:
    print("Downloading NLTK punkt...")  # kalo belum ada, download
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')  # cek punkt_tab (jika butuh)
except LookupError:
    print("Downloading NLTK punkt_tab...")
    nltk.download('punkt_tab')

# Global variables
model = None  # nanti diisi model ML kalo ada / setelah dilatih
vectorizer = None  # nanti diisi TF-IDF vectorizer
classes = ['negatif', 'netral', 'positif']  # label sentimen
X_train = None  # data latih (nanti diisi kalo bikin model)
y_train = None
X_test = None  # data uji
y_test = None

# Daftar kata kasar yang HARUS negatif
# (kata-kata ini sengaja diprioritaskan jadi NEGATIF apapun konteksnya)
STRONG_NEGATIVE_WORDS = {
    'kontol', 'anjing', 'bangsat', 'goblok', 'bodoh', 'tolol', 'idiot',
    'sial', 'celaka', 'mampus', 'setan', 'iblis', 'sialan', 'brengsek',
    'kampret', 'jancok', 'jancuk', 'bajingan', 'keparat', 'memek', 'tetek',
    'ngentot', 'pepek', 'pantek', 'bencong', 'banci', 'cacat', 'gila',
    'sinting', 'edan', 'gembel', 'miskin', 'kafir', 'babi', 'bego'
}

def create_simple_model():
    """Membuat model sederhana langsung di Flask.
    Fungsi ini dipake kalo gak nemu model tersimpan di disk — jadi bikin model dummy
    supaya API tetep jalan waktu pertama kali.
    """
    global model, vectorizer, X_train, y_train, X_test, y_test
    
    print("Creating simple sentiment analysis model...")
    
    # Data training yang lebih komprehensif (contoh kecil)
    # Ini cuma contoh supaya model bisa dilatih lokal tanpa dataset besar
    training_data = [
        # Positive samples
        ("aplikasi bagus sangat suka", "positif"),
        ("mantap keren recommended", "positif"),
        ("sangat membantu berguna", "positif"),
        ("terbaik luar biasa", "positif"),
        ("puas senang gembira", "positif"),
        ("cepat responsif lancar", "positif"),
        ("fitur lengkap komplit", "positif"),
        ("gratis hemat efisien", "positif"),
        ("wow keren mantap bagus", "positif"),
        ("sangat memuaskan baik", "positif"),
        
        # Negative samples  
        ("jelek buruk tidak suka", "negatif"),
        ("error bug crash", "negatif"),
        ("lambat lemot hang", "negatif"),
        ("bosan males mengecewakan", "negatif"),
        ("susah ribet sulit", "negatif"),
        ("iklan banyak ganggu", "negatif"),
        ("hapus uninstall sampah", "negatif"),
        ("tidak berguna percuma", "negatif"),
        ("gagal tidak bisa error", "negatif"),
        ("kecewa banget parah", "negatif"),
        
        # Kata kasar samples
        ("kontol anjing bangsat", "negatif"),
        ("goblok bodoh tolol", "negatif"),
        ("sial celaka brengsek", "negatif"),
        
        # Neutral samples
        ("biasa biasa standar", "netral"),
        ("lumayan cukup acceptable", "netral"),
        ("normal biasa aja", "netral"),
        ("standar reguler medium", "netral"),
    ]
    
    # Pisahkan teks dan label — unzip list of tuples jadi dua tuple: texts & labels
    texts, labels = zip(*training_data)
    
    # Buat vectorizer sederhana (TF-IDF)
    # max_features batasi ukuran vocabulary supaya gak gedhe banget
    vectorizer = TfidfVectorizer(
        max_features=500,
        min_df=1,
        max_df=0.9,
        stop_words=None,
        ngram_range=(1, 2)  # pake unigram + bigram
    )
    
    # Fit vectorizer ke data teks lalu transform jadi matriks fitur X
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)
    
    # Split data untuk evaluasi: latih 70% - uji 30%
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Latih model Naive Bayes (MultinomialNB cocok buat TF-IDF)
    model = MultinomialNB(alpha=0.5)  # alpha smoothing
    model.fit(X_train, y_train)
    
    # Print informasi ringkes supaya paham apa yang terjadi
    print("✓ Simple model created successfully")
    print(f"✓ Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"✓ Classes: {model.classes_}")
    print(f"✓ Training data: {X_train.shape[0]} samples")
    print(f"✓ Testing data: {X_test.shape[0]} samples")

def load_or_create_model():
    """Load model yang ada atau buat yang baru.
    Kalo file model & vectorizer ada di MODEL_PATH => load, kalo ndak => bikin simple model.
    """
    global model, vectorizer, X_train, y_train, X_test, y_test
    
    print("Loading or creating model...")
    
    try:
        # Path file yang diharapkan (nama standar)
        model_path = os.path.join(MODEL_PATH, 'naive_bayes_best_model.joblib')
        vectorizer_path = os.path.join(MODEL_PATH, 'tfidf_vectorizer.pkl')
        
        # Kalo kedua file ada, kita muat dari disk supaya gak harus latih ulang
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            print("Loading existing model...")
            model = joblib.load(model_path)  # joblib muat model
            with open(vectorizer_path, 'rb') as f:
                vectorizer = pickle.load(f)  # pickle muat vectorizer
            print("✓ Existing model loaded successfully")
        else:
            # Kalo ndak ada file model, bikin simple model tadi
            print("No existing model found, creating simple model...")
            create_simple_model()
            
    except Exception as e:
        # Kalo error waktu load (misal file korup), fallback bikin model sederhana
        print(f"❌ Error loading existing model: {e}")
        print("Creating simple model as fallback...")
        create_simple_model()

# Initialize stemmer
factory = StemmerFactory()  # buat pabrik stemmer
stemmer = factory.create_stemmer()  # create stemmer instance

def preprocess_text(text):
    """Fungsi preprocessing lengkap untuk deployment."""
    # Validasi input: kalo kosong atau bukan string, balikin list kosong
    if not text or not isinstance(text, str):
        return []
    
    try:
        # Cleaning: hapus URL, angka, karakter non-kata, spasi berlebih
        text = re.sub(r'http\S+|www\.\S+', '', text)  # hapus link
        text = re.sub(r'\d+', '', text)  # hapus angka
        text = re.sub(r'[^\w\s]', '', text)  # hapus tanda baca
        text = re.sub(r'\s+', ' ', text).strip()  # rapihin spasi
        text = text.lower()  # kecilkan semua huruf supaya konsisten
        
        # Tokenization: pecah ke kata-kata
        tokens = word_tokenize(text)
        
        # Stemming: ubah kata ke bentuk dasar (contoh: 'mencintai' -> 'cinta')
        tokens = [stemmer.stem(token) for token in tokens]
        
        # Filter empty tokens (hapus token kosong)
        tokens = [token for token in tokens if token.strip()]
        
        return tokens
        
    except Exception as e:
        # Kalo ada error waktu preprocessing, fallback pake split sederhana
        print(f"Error in preprocessing: {e}")
        return text.split()  # simple fallback

def contains_strong_negative(tokens):
    """Cek apakah ada kata kasar dalam tokens."""
    # kembalikan True kalo ada minimal satu kata dalam daftar STRONG_NEGATIVE_WORDS
    return any(token in STRONG_NEGATIVE_WORDS for token in tokens)

def enhanced_sentiment_analysis(tokens):
    """Analisis sentimen yang lebih cerdas.
    - Prioritas 1: kata kasar -> langsung negatif dengan confidence tinggi
    - Kalo ndak ada kata kasar: hitung skor berdasarkan kata positif/negatif sederhana
    """
    if not tokens:
        # kalo ndak ada token, anggap netral
        return 'netral', 0.5, {'negatif': 0.33, 'netral': 0.34, 'positif': 0.33}
    
    # PRIORITAS 1: Jika ada kata kasar, langsung NEGATIF
    if contains_strong_negative(tokens):
        confidence = 0.98  # nilai kepercayaan tinggi kalo ada kata kasar
        probabilities = {
            'negatif': confidence,
            'netral': 0.01,
            'positif': 0.01
        }
        return 'negatif', confidence, probabilities
    
    # Kata kunci untuk setiap sentiment (bentuk sederhana)
    positive_words = {
        'bagus', 'mantap', 'keren', 'baik', 'suka', 'senang', 'puas', 'hebat', 
        'luar biasa', 'rekomend', 'cepat', 'lancar', 'mudah', 'hemat', 'gratis',
        'manfaat', 'asik', 'seru', 'wow', 'ok', 'oke', 'nice', 'good', 'great',
        'fantastis', 'istimewa', 'memuaskan', 'recommend', 'sempurna', 'cinta'
    }
    
    negative_words = {
        'jelek', 'buruk', 'gagal', 'error', 'bug', 'lambat', 'lemot', 'susah', 
        'sulit', 'ribet', 'bosan', 'male', 'hapus', 'sampah', 'crash', 'hang',
        'patah', 'rusak', 'mogok', 'kecewa', 'cewa', 'parah', 'payah', 'jahat',
        'mengecewakan', 'menyesal', 'kacau', 'berantakan', 'benci', 'marah'
    }
    
    # Hitung skor berdasarkan kemunculan kata kunci
    positive_score = sum(1 for token in tokens if token in positive_words)
    negative_score = sum(1 for token in tokens if token in negative_words)
    
    total_score = positive_score + negative_score
    
    # Kalo gak ada kata positif/negatif -> netral
    if total_score == 0:
        return 'netral', 0.5, {'negatif': 0.33, 'netral': 0.34, 'positif': 0.33}
    
    # Kalo skor positif lebih banyak, prediksi positif dengan confidence yang dihitung
    if positive_score > negative_score:
        confidence = min(0.95, 0.7 + (positive_score / total_score * 0.3))
        probabilities = {
            'positif': confidence,
            'netral': (1 - confidence) / 2,
            'negatif': (1 - confidence) / 2
        }
        return 'positif', confidence, probabilities
        
    # Kalo skor negatif lebih banyak, prediksi negatif
    elif negative_score > positive_score:
        confidence = min(0.95, 0.7 + (negative_score / total_score * 0.3))
        probabilities = {
            'negatif': confidence,
            'netral': (1 - confidence) / 2,
            'positif': (1 - confidence) / 2
        }
        return 'negatif', confidence, probabilities
        
    else:
        # Kalo imbang -> netral
        return 'netral', 0.5, {'negatif': 0.33, 'netral': 0.34, 'positif': 0.33}

# Initialize components
load_or_create_model()  # load model kalo ada, kalo ndak ada bikin simple model

@app.route('/')
def home():
    """Home page dengan form input."""
    # render_template cari file index.html di folder templates (Flask)
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk prediction API."""
    try:
        # Check if it's form data or JSON
        if request.content_type == 'application/json':
            # Kalo JSON -> ambil key 'text'
            data = request.get_json()
            if not data or 'text' not in data:
                return jsonify({'error': 'No text provided'}), 400
            text = data['text']
        else:
            # Form data dari HTML form
            text = request.form.get('text', '')
            if not text:
                return jsonify({'error': 'No text provided'}), 400
        
        # Cek kosong (hanya spasi)
        if not text.strip():
            return jsonify({'error': 'Text is empty'}), 400
        
        print(f"Processing text: {text}")  # log input untuk debugging
        
        # Preprocess text -> jadi token-token (stemming, bersihin)
        tokens = preprocess_text(text)
        print(f"Tokens: {tokens}")  # log tokens
        
        # Kalo preprocessing keluarkan kosong -> error
        if not tokens:
            return jsonify({
                'error': 'No valid tokens after preprocessing',
                'original_text': text,
                'status': 'error'
            }), 400
        
        # PRIORITAS: Cek dulu apakah ada kata kasar -> langsung pake keyword analysis
        if contains_strong_negative(tokens):
            print("⚠️  Strong negative word detected, using keyword analysis")
            sentiment, confidence, probabilities = enhanced_sentiment_analysis(tokens)
            method = 'strong_negative_keyword'
        
        # Jika tidak ada kata kasar, coba ML model (kalo model & vectorizer ada)
        elif model and vectorizer:
            try:
                # Gabung tokens lagi jadi string untuk vectorizer
                text_combined = ' '.join(tokens)
                text_vectorized = vectorizer.transform([text_combined])
                prediction = model.predict(text_vectorized)[0]
                probability = model.predict_proba(text_vectorized)[0]
                
                # Bikin dict probabilities sesuai classes
                prob_dict = {str(cls): float(prob) for cls, prob in zip(model.classes_, probability)}
                confidence = float(max(probability))
                
                response = {
                    'text': text,
                    'sentiment': str(prediction),
                    'confidence': confidence,
                    'probabilities': prob_dict,
                    'method': 'ml_model',
                    'status': 'success'
                }
                
                print(f"ML Model result: {prediction} (confidence: {confidence:.3f})")  # log hasil
                return jsonify(response)  # return langsung kalo sukses
                
            except Exception as e:
                # Kalo model ML error, fallback ke enhanced keyword analysis
                print(f"ML model failed: {e}, using enhanced analysis...")
                sentiment, confidence, probabilities = enhanced_sentiment_analysis(tokens)
                method = 'enhanced_keyword_fallback'
        
        # Fallback: kalo model ndak ada atau ML gagal, pake enhanced keyword-based
        else:
            sentiment, confidence, probabilities = enhanced_sentiment_analysis(tokens)
            method = 'enhanced_keyword'
        
        # Kalo sampe sini, balikin hasil dari keyword-based path
        response = {
            'text': text,
            'sentiment': sentiment,
            'confidence': confidence,
            'probabilities': probabilities,
            'method': method,
            'status': 'success'
        }
        
        print(f"Final result: {sentiment} (confidence: {confidence:.3f})")
        return jsonify(response)
        
    except Exception as e:
        # Tangani error tak terduga
        print(f"Prediction error: {e}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Endpoint untuk batch prediction."""
    try:
        data = request.get_json()
        if not data or 'texts' not in data:
            return jsonify({'error': 'No texts provided'}), 400
        
        texts = data['texts']
        if not isinstance(texts, list):
            return jsonify({'error': 'Texts must be a list'}), 400
        
        results = []
        # Loop tiap teks di list
        for text in texts:
            if not isinstance(text, str):
                continue  # skip kalo bukan string
                
            tokens = preprocess_text(text)
            if tokens:
                # Priority check for strong negative words
                if contains_strong_negative(tokens):
                    sentiment, confidence, _ = enhanced_sentiment_analysis(tokens)
                    method = 'strong_negative_keyword'
                elif model and vectorizer:
                    try:
                        text_combined = ' '.join(tokens)
                        text_vectorized = vectorizer.transform([text_combined])
                        sentiment = model.predict(text_vectorized)[0]
                        probability = model.predict_proba(text_vectorized)[0]
                        confidence = float(max(probability))
                        method = 'ml_model'
                    except:
                        # Kalo model error untuk item ini -> fallback keyword
                        sentiment, confidence, _ = enhanced_sentiment_analysis(tokens)
                        method = 'enhanced_keyword'
                else:
                    # Kalo model ndak ada -> pake keyword-based
                    sentiment, confidence, _ = enhanced_sentiment_analysis(tokens)
                    method = 'enhanced_keyword'
                
                # Tambahin hasil ke list results
                results.append({
                    'text': text,
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'method': method
                })
        
        # Balikin semua hasil sekaligus
        return jsonify({
            'results': results,
            'total_processed': len(results),
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Endpoint untuk mendapatkan informasi model."""
    # Tipe model kalo model terload, kalo ndak pake enhanced keyword
    model_type = "MultinomialNB" if model else "Enhanced Keyword-based"
    vocab_size = len(vectorizer.vocabulary_) if vectorizer else 0
    
    return jsonify({
        'model_type': model_type,
        'vocabulary_size': vocab_size,
        'classes': classes,
        'training_samples': X_train.shape[0] if X_train is not None else 0,
        'testing_samples': X_test.shape[0] if X_test is not None else 0,
        'strong_negative_words_count': len(STRONG_NEGATIVE_WORDS),
        'method': 'ml_model' if model else 'enhanced_keyword'
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    # Balikin status sederhana biar monitoring gampang
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'training_data_loaded': X_train is not None,
        'service': 'Sentiment Analysis API'
    })

if __name__ == '__main__':
    # Info startup (cuma log ke console)
    print("🚀 Starting Sentiment Analysis API...")
    print(f"📊 Model: {'Trained Model' if model else 'Enhanced Keyword-based'}")
    if vectorizer:
        print(f"🔤 Vocabulary size: {len(vectorizer.vocabulary_)}")
    if X_train is not None:
        print(f"📚 Training data: {X_train.shape[0]} samples")
        print(f"🧪 Testing data: {X_test.shape[0]} samples")
    print(f"🚫 Strong negative words: {len(STRONG_NEGATIVE_WORDS)} words")
    print("🌐 Server running on http://localhost:5000")
    
    # Jalankan Flask app (debug True buat development, jangan pake di production)
    app.run(debug=True, host='0.0.0.0', port=5000)
