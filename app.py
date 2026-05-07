from flask import Flask, request, render_template_string
import pickle
import random
import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Global variables
books = None
similarity = None

# Initialize model - THIS WILL CREATE THE FILES IF THEY DON'T EXIST
def init_model():
    global books, similarity
    
    model_path = "model/books.pkl"
    similarity_path = "model/similarity.pkl"
    
    # Check if model files exist
    if os.path.exists(model_path) and os.path.exists(similarity_path):
        # Load existing model
        books = pickle.load(open(model_path, "rb"))
        similarity = pickle.load(open(similarity_path, "rb"))
        print("✅ Model loaded successfully!")
    else:
        # Train new model
        print("🔄 Training model on first run...")
        os.makedirs("model", exist_ok=True)
        
        # Load dataset
        df = pd.read_csv("data/books.csv")
        
        # Create features
        df["features"] = df["author"] + " " + df["genre"]
        
        # Convert to vectors
        cv = CountVectorizer()
        matrix = cv.fit_transform(df["features"])
        
        # Calculate similarity
        similarity = cosine_similarity(matrix)
        books = df
        
        # Save model files
        pickle.dump(books, open(model_path, "wb"))
        pickle.dump(similarity, open(similarity_path, "wb"))
        pickle.dump(cv, open("model/vectorizer.pkl", "wb"))
        
        print(f"✅ Model trained and saved! {len(books)} books loaded.")

# Call init when app starts
init_model()

# Beautiful Book Quotes
BOOK_QUOTES = [
    {"quote": "“A reader lives a thousand lives before he dies.”", "author": "George R.R. Martin", "emoji": "📖"},
    {"quote": "“Books are a uniquely portable magic.”", "author": "Stephen King", "emoji": "✨"},
    {"quote": "“Reading is to the mind what exercise is to the body.”", "author": "Joseph Addison", "emoji": "💪"},
    {"quote": "“The more that you read, the more things you will know.”", "author": "Dr. Seuss", "emoji": "🌟"},
    {"quote": "“Knowledge is power. Information is liberating.”", "author": "Kofi Annan", "emoji": "⚡"},
    {"quote": "“Today a reader, tomorrow a leader.”", "author": "Margaret Fuller", "emoji": "👑"},
]

# Category to genre mapping
CATEGORY_MAP = {
    'ai': 'ai', 'machine learning': 'ai', 'ml': 'ai',
    'motivation': 'motivation', 'success': 'motivation',
    'programming': 'programming', 'coding': 'programming', 'python': 'programming',
    'business': 'business', 'startup': 'business', 'entrepreneurship': 'business',
    'self-help': 'self-help', 'self help': 'self-help',
    'finance': 'finance', 'investing': 'finance', 'money': 'finance', 'wealth': 'finance',
    'leadership': 'leadership', 'management': 'leadership',
    'productivity': 'productivity',
    'data science': 'data science', 'analytics': 'data science',
    'psychology': 'psychology', 'philosophy': 'philosophy', 'biography': 'biography'
}

def recommend_by_genre(genre, limit=12):
    if books is None:
        return []
    genre_lower = genre.lower()
    matches = books[books['genre'].str.lower().str.contains(genre_lower)]
    if matches.empty:
        return []
    
    result = []
    for _, row in matches.iterrows():
        if row['title'] not in result:
            result.append(row['title'])
    
    for idx in matches.index[:3]:
        distances = list(enumerate(similarity[idx]))
        sorted_books = sorted(distances, key=lambda x: x[1], reverse=True)[1:8]
        for i in sorted_books:
            title = books.iloc[i[0]].title
            if title not in result:
                result.append(title)
    
    return result[:limit]

def recommend_by_query(query, limit=12):
    if books is None or similarity is None:
        return []
    
    query_lower = query.lower()
    
    for cat_key, cat_genre in CATEGORY_MAP.items():
        if cat_key in query_lower or query_lower in cat_key:
            return recommend_by_genre(cat_genre, limit)
    
    matches = books[
        books["title"].str.lower().str.contains(query_lower) |
        books["genre"].str.lower().str.contains(query_lower)
    ]
    
    if matches.empty:
        return []
    
    index = matches.index[0]
    distances = list(enumerate(similarity[index]))
    sorted_books = sorted(distances, key=lambda x: x[1], reverse=True)[1:limit+5]
    
    recs = []
    for i in matches.index:
        if books.iloc[i].title not in recs:
            recs.append(books.iloc[i].title)
    
    for i in sorted_books:
        title = books.iloc[i[0]].title
        if title not in recs:
            recs.append(title)
    
    return recs[:limit]

def recommend(query):
    if not query or query.strip() == "":
        return []
    return recommend_by_query(query)

def get_book_details(title):
    if books is None:
        return {'author': 'Unknown', 'genre': 'General', 'year': 'N/A', 'rating': 'N/A'}
    try:
        book = books[books["title"] == title]
        if not book.empty:
            return {
                'author': book.iloc[0]['author'],
                'genre': book.iloc[0]['genre'],
                'year': int(book.iloc[0]['year']) if 'year' in book.columns else 'N/A',
                'rating': float(book.iloc[0]['rating']) if 'rating' in book.columns else 'N/A'
            }
    except:
        pass
    return {'author': 'Unknown', 'genre': 'General', 'year': 'N/A', 'rating': 'N/A'}

def get_category_bg(category):
    bg = {
        'ai': 'linear-gradient(135deg, #0f0c29, #302b63, #24243e)',
        'motivation': 'linear-gradient(135deg, #f12711, #f5af19)',
        'programming': 'linear-gradient(135deg, #0f2027, #203a43, #2c5364)',
        'business': 'linear-gradient(135deg, #1a2980, #26d0ce)',
        'finance': 'linear-gradient(135deg, #11998e, #38ef7d)',
        'leadership': 'linear-gradient(135deg, #ba8b02, #181818)',
        'productivity': 'linear-gradient(135deg, #eb3349, #f45c43)',
        'default': 'linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%)'
    }
    for key in bg:
        if key in category.lower():
            return bg[key]
    return bg['default']

# HTML TEMPLATE (same as your existing one)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<title>📚 Smart Book Recommender | Global Book Discovery</title>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700&family=Poppins:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: 'Poppins', sans-serif;
    background: var(--bg-gradient);
    color: white;
    min-height: 100vh;
    transition: background 0.5s ease;
}
.container { max-width: 1400px; margin: 0 auto; padding: 20px; }
.header { text-align: center; padding: 40px 20px 20px; }
.header h1 { font-family: 'Playfair Display', serif; font-size: 3.5em; background: linear-gradient(135deg, #fff, #ffd89b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.quote-card { background: rgba(255,255,255,0.12); backdrop-filter: blur(15px); border-radius: 30px; padding: 25px 35px; margin: 20px auto; max-width: 700px; text-align: center; }
.quote-text { font-family: 'Playfair Display', serif; font-size: 1.2em; font-style: italic; }
.search-wrapper { background: rgba(255,255,255,0.1); backdrop-filter: blur(15px); border-radius: 60px; padding: 8px; max-width: 600px; margin: 30px auto; display: flex; gap: 10px; }
.search-wrapper input { flex: 1; padding: 14px 20px; border: none; border-radius: 50px; outline: none; }
.search-wrapper button { padding: 14px 30px; border: none; border-radius: 50px; background: linear-gradient(135deg, #ff7eb3, #ff758c); color: white; cursor: pointer; font-weight: bold; }
.section-title { text-align: center; margin: 40px 0 25px; font-size: 2em; font-family: 'Playfair Display', serif; }
.category-grid { display: flex; justify-content: center; flex-wrap: wrap; gap: 12px; margin: 25px 0; }
.cat-btn { padding: 10px 22px; border: none; border-radius: 50px; background: rgba(255,255,255,0.9); color: #4a2c6d; cursor: pointer; font-weight: 600; transition: all 0.3s; }
.cat-btn:hover { transform: translateY(-3px); background: white; }
.books-grid { display: flex; justify-content: center; flex-wrap: wrap; gap: 25px; margin-top: 30px; }
.book-card { background: rgba(255,255,255,0.95); color: #333; padding: 15px; border-radius: 20px; width: 180px; cursor: pointer; transition: all 0.3s; }
.book-card:hover { transform: translateY(-10px); box-shadow: 0 20px 40px rgba(0,0,0,0.3); }
.book-card img { width: 140px; height: 190px; border-radius: 12px; object-fit: cover; }
.book-card p { margin: 10px 0 0; font-weight: 600; font-size: 12px; text-align: center; }
.book-rating { color: gold; font-size: 11px; margin-top: 5px; }
.trending-section { background: rgba(255,255,255,0.08); backdrop-filter: blur(15px); border-radius: 30px; padding: 30px; margin-top: 50px; }
.trending-tags { display: flex; justify-content: center; flex-wrap: wrap; gap: 12px; margin-top: 20px; }
.trending-tag { background: rgba(255,255,255,0.15); padding: 10px 22px; border-radius: 50px; cursor: pointer; transition: all 0.3s; }
.trending-tag:hover { background: #ff7eb3; transform: scale(1.03); }
.footer { text-align: center; padding: 40px 20px 20px; margin-top: 50px; border-top: 1px solid rgba(255,255,255,0.15); }
.footer-stats { display: flex; justify-content: center; gap: 40px; flex-wrap: wrap; margin: 20px 0; }
.footer-stat { text-align: center; }
.footer-stat-icon { font-size: 1.8em; }
.footer-stat-value { font-weight: bold; font-size: 16px; }
.loading { display: none; text-align: center; padding: 30px; }
.modal { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.85); z-index: 1000; align-items: center; justify-content: center; }
.modal-content { background: white; color: #333; padding: 35px; max-width: 400px; border-radius: 30px; text-align: center; }
.modal-content button { margin-top: 20px; padding: 10px 30px; background: linear-gradient(135deg, #667eea, #764ba2); color: white; border: none; border-radius: 50px; cursor: pointer; }
.no-results { background: rgba(255,255,255,0.12); padding: 40px; border-radius: 25px; text-align: center; margin-top: 30px; }
@media (max-width: 768px) { .header h1 { font-size: 2.2em; } .book-card { width: 150px; } .book-card img { width: 115px; height: 165px; } }
</style>
<script>
const quotes = {{ quotes | tojson }};
let currentQuoteIndex = 0;
function changeQuote() {
    const quoteContent = document.getElementById('quoteContent');
    if(quoteContent) quoteContent.style.opacity = '0';
    setTimeout(() => {
        currentQuoteIndex = (currentQuoteIndex + 1) % quotes.length;
        const quote = quotes[currentQuoteIndex];
        document.getElementById('quoteEmoji').innerText = quote.emoji;
        document.getElementById('quoteText').innerText = quote.quote;
        document.getElementById('quoteAuthor').innerText = '— ' + quote.author;
        if(quoteContent) quoteContent.style.opacity = '1';
    }, 500);
}
setInterval(changeQuote, 5000);
function fillCategory(cat) {
    document.getElementById("searchInput").value = cat;
    document.getElementById("searchForm").submit();
    document.getElementById("loading").style.display = "block";
}
function fillTrending(topic) {
    document.getElementById("searchInput").value = topic;
    document.getElementById("searchForm").submit();
    document.getElementById("loading").style.display = "block";
}
function showBookDetails(title, author, genre, year, rating) {
    document.getElementById('modalTitle').innerText = title;
    document.getElementById('modalAuthor').innerHTML = '✍️ Author: ' + author;
    document.getElementById('modalGenre').innerHTML = '📚 Genre: ' + genre;
    document.getElementById('modalYear').innerHTML = '📅 Year: ' + year;
    document.getElementById('modalRating').innerHTML = '⭐ Rating: ' + rating + '/5';
    document.getElementById('bookModal').style.display = 'flex';
}
function closeModal() { document.getElementById('bookModal').style.display = 'none'; }
window.onload = () => {
    {% if recs is not none and recs|length > 0 %}
    setTimeout(() => { document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 300);
    {% endif %}
}
window.onclick = function(event) { if (event.target == document.getElementById('bookModal')) closeModal(); }
</script>
</head>
<body style="--bg-gradient: {{ bg_gradient }}">
<div class="container">
    <div class="header">
        <h1>📚 Smart Book Recommender</h1>
        <p>✨ AI-Powered Book Discovery for Knowledge Seekers ✨</p>
        <p style="font-size: 14px; margin-top: 10px;">🌍 Global Link: Connecting Readers Worldwide</p>
    </div>
    <div class="quote-card">
        <div id="quoteContent" class="quote-content">
            <div id="quoteEmoji" class="quote-emoji">{{ quotes[0].emoji }}</div>
            <div id="quoteText" class="quote-text">“{{ quotes[0].quote }}”</div>
            <div id="quoteAuthor" class="quote-author">— {{ quotes[0].author }}</div>
        </div>
    </div>
    
    <form id="searchForm" method="post" onsubmit="showLoading()">
        <div class="search-wrapper">
            <input type="text" id="searchInput" name="book" placeholder="🔮 Search by title, genre, or topic... (AI, Motivation, Business, Finance)">
            <button type="submit">🔍 Discover</button>
        </div>
    </form>
    
    <div class="section-title">📖 Browse Categories</div>
    <div class="category-grid">
        <button class="cat-btn" onclick="fillCategory('ai')">🤖 AI & ML</button>
        <button class="cat-btn" onclick="fillCategory('machine learning')">🧠 Machine Learning</button>
        <button class="cat-btn" onclick="fillCategory('programming')">💻 Programming</button>
        <button class="cat-btn" onclick="fillCategory('python')">🐍 Python</button>
        <button class="cat-btn" onclick="fillCategory('data science')">📊 Data Science</button>
        <button class="cat-btn" onclick="fillCategory('motivation')">💪 Motivation</button>
        <button class="cat-btn" onclick="fillCategory('success')">🏆 Success</button>
        <button class="cat-btn" onclick="fillCategory('business')">📈 Business</button>
        <button class="cat-btn" onclick="fillCategory('startup')">🚀 Startup</button>
        <button class="cat-btn" onclick="fillCategory('self-help')">🧠 Self Help</button>
        <button class="cat-btn" onclick="fillCategory('finance')">💰 Finance</button>
        <button class="cat-btn" onclick="fillCategory('investing')">📊 Investing</button>
        <button class="cat-btn" onclick="fillCategory('leadership')">👔 Leadership</button>
        <button class="cat-btn" onclick="fillCategory('productivity')">⚡ Productivity</button>
        <button class="cat-btn" onclick="fillCategory('psychology')">🎭 Psychology</button>
        <button class="cat-btn" onclick="fillCategory('philosophy')">💭 Philosophy</button>
        <button class="cat-btn" onclick="fillCategory('biography')">📖 Biography</button>
    </div>
    
    <div id="loading" class="loading"><div class="book-spinner">📖</div><p>Finding your perfect books...</p></div>
    
    <div id="resultsSection">
        {% if recs is not none %}
            {% if recs|length == 0 %}
                <div class="no-results">
                    <p>📖 No books found. Try another category!</p>
                    <p style="margin-top: 10px;">💡 Try: AI, Programming, Motivation, Business, Finance, Leadership, Productivity</p>
                </div>
            {% else %}
                <div class="section-title">🎯 Recommended For You</div>
                <div class="books-grid">
                    {% for r in recs %}
                    {% set details = book_details[r] %}
                    <div class="book-card" onclick="showBookDetails('{{ r }}', '{{ details.author }}', '{{ details.genre }}', '{{ details.year }}', '{{ details.rating }}')">
                        <img src="https://covers.openlibrary.org/b/title/{{ r }}-M.jpg" onerror="this.src='https://via.placeholder.com/140x190?text=📖'">
                        <p>{{ r[:35] }}{% if r|length > 35 %}...{% endif %}</p>
                        <div class="book-rating">⭐ {{ details.rating }}</div>
                    </div>
                    {% endfor %}
                </div>
            {% endif %}
        {% endif %}
    </div>
    
    <div class="trending-section">
        <div class="section-title">🔥 Trending Topics</div>
        <div class="trending-tags">
            <span class="trending-tag" onclick="fillTrending('ai')">🤖 AI</span>
            <span class="trending-tag" onclick="fillTrending('machine learning')">📊 ML</span>
            <span class="trending-tag" onclick="fillTrending('python')">🐍 Python</span>
            <span class="trending-tag" onclick="fillTrending('data science')">📈 Data Science</span>
            <span class="trending-tag" onclick="fillTrending('motivation')">💪 Motivation</span>
            <span class="trending-tag" onclick="fillTrending('business')">💼 Business</span>
            <span class="trending-tag" onclick="fillTrending('startup')">🚀 Startup</span>
            <span class="trending-tag" onclick="fillTrending('finance')">💰 Finance</span>
            <span class="trending-tag" onclick="fillTrending('investing')">📊 Investing</span>
            <span class="trending-tag" onclick="fillTrending('leadership')">👔 Leadership</span>
            <span class="trending-tag" onclick="fillTrending('productivity')">⚡ Productivity</span>
            <span class="trending-tag" onclick="fillTrending('self-help')">🧠 Self Help</span>
            <span class="trending-tag" onclick="fillTrending('psychology')">🎭 Psychology</span>
        </div>
    </div>
    
    <div class="footer">
        <div class="footer-stats">
            <div class="footer-stat"><div class="footer-stat-icon">📚</div><div class="footer-stat-value">100+ Books</div></div>
            <div class="footer-stat"><div class="footer-stat-icon">🤖</div><div class="footer-stat-value">AI-Powered</div></div>
            <div class="footer-stat"><div class="footer-stat-icon">🎯</div><div class="footer-stat-value">Cosine Similarity</div></div>
            <div class="footer-stat"><div class="footer-stat-icon">🌍</div><div class="footer-stat-value">Global Access</div></div>
        </div>
        <p style="font-size: 12px;">🌍 <strong>Global Link:</strong> Connecting readers worldwide through intelligent recommendations</p>
        <p style="font-size: 11px; margin-top: 10px;">💡 Content-Based Recommender System | Academic Project</p>
    </div>
</div>

<div id="bookModal" class="modal">
    <div class="modal-content">
        <h2 id="modalTitle"></h2>
        <p id="modalAuthor"></p>
        <p id="modalGenre"></p>
        <p id="modalYear"></p>
        <p id="modalRating"></p>
        <button onclick="closeModal()">Close</button>
    </div>
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    recs = None
    bg_gradient = "linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%)"
    
    if request.method == "POST":
        book = request.form["book"]
        recs = recommend(book)
        bg_gradient = get_category_bg(book)
    
    book_details = {}
    if books is not None:
        for _, row in books.iterrows():
            book_details[row['title']] = {
                'author': row['author'],
                'genre': row['genre'],
                'year': int(row['year']) if 'year' in row else 'N/A',
                'rating': float(row['rating']) if 'rating' in row else 'N/A'
            }
    
    return render_template_string(HTML_TEMPLATE, 
                                  recs=recs, 
                                  book_details=book_details,
                                  quotes=BOOK_QUOTES,
                                  bg_gradient=bg_gradient)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)