"""
AI Recommendation Logic - Python Project
Author: Zeeshan khan
Description: An interactive, beginner-friendly recommendation system utilizing rule-based
             filtering, TF-IDF + Cosine Similarity matching, and a custom recommendation score.
"""

import os
import random
import difflib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Define a clean style for visual charts
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 13,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.titlesize': 14
})


def create_sample_dataset() -> pd.DataFrame:
    """
    Creates and returns a sample dataset containing 35 diverse items across
    5 categories (Movies, Books, Courses, Games, Music) with rich attributes.
    """
    data = [
        # --- MOVIES (7 items) ---
        {"Item Name": "Inception", "Category": "Movies", "Genre": "Sci-Fi", "Rating": 4.8, "Popularity": 95, "Price": 14.99, "Difficulty Level": "Advanced", "Tags": "sci-fi mind-bending thriller christopher-nolan action dreaming heist"},
        {"Item Name": "The Matrix", "Category": "Movies", "Genre": "Sci-Fi", "Rating": 4.7, "Popularity": 92, "Price": 9.99, "Difficulty Level": "Intermediate", "Tags": "sci-fi cyberpunk action virtual-reality keanu-reeves classic"},
        {"Item Name": "Interstellar", "Category": "Movies", "Genre": "Sci-Fi", "Rating": 4.9, "Popularity": 97, "Price": 12.99, "Difficulty Level": "Advanced", "Tags": "sci-fi space exploration family emotional physics hans-zimmer"},
        {"Item Name": "Spirited Away", "Category": "Movies", "Genre": "Animation", "Rating": 4.6, "Popularity": 88, "Price": 19.99, "Difficulty Level": "Beginner", "Tags": "animation anime fantasy family emotional japanese miyazaki ghibli"},
        {"Item Name": "Pulp Fiction", "Category": "Movies", "Genre": "Crime", "Rating": 4.5, "Popularity": 89, "Price": 7.99, "Difficulty Level": "Advanced", "Tags": "crime cult classic dark-comedy quentin-tarantino drama retro"},
        {"Item Name": "Parasite", "Category": "Movies", "Genre": "Thriller", "Rating": 4.6, "Popularity": 91, "Price": 14.99, "Difficulty Level": "Intermediate", "Tags": "thriller drama social-commentary dark-comedy korean oscar suspense"},
        {"Item Name": "Whiplash", "Category": "Movies", "Genre": "Drama", "Rating": 4.5, "Popularity": 85, "Price": 9.99, "Difficulty Level": "Intermediate", "Tags": "drama music obsession jazz drumming intense competition masterpiece"},

        # --- BOOKS (7 items) ---
        {"Item Name": "To Kill a Mockingbird", "Category": "Books", "Genre": "Classic", "Rating": 4.8, "Popularity": 90, "Price": 8.99, "Difficulty Level": "Beginner", "Tags": "classic fiction drama justice historical racism litigation"},
        {"Item Name": "1984", "Category": "Books", "Genre": "Dystopian", "Rating": 4.7, "Popularity": 93, "Price": 7.99, "Difficulty Level": "Intermediate", "Tags": "dystopian classic politics surveillance sci-fi thought-control freedom"},
        {"Item Name": "The Hobbit", "Category": "Books", "Genre": "Fantasy", "Rating": 4.8, "Popularity": 91, "Price": 10.99, "Difficulty Level": "Beginner", "Tags": "fantasy adventure classic bilbo tolkien magic journey rings"},
        {"Item Name": "Atomic Habits", "Category": "Books", "Genre": "Self-Help", "Rating": 4.6, "Popularity": 94, "Price": 15.99, "Difficulty Level": "Beginner", "Tags": "self-help productivity habits psychology improvement motivation business"},
        {"Item Name": "Clean Code", "Category": "Books", "Genre": "Programming", "Rating": 4.7, "Popularity": 85, "Price": 29.99, "Difficulty Level": "Intermediate", "Tags": "programming coding software-engineering tutorial development tech guide"},
        {"Item Name": "Dune", "Category": "Books", "Genre": "Sci-Fi", "Rating": 4.5, "Popularity": 88, "Price": 9.99, "Difficulty Level": "Advanced", "Tags": "sci-fi space-opera fantasy classic desert politics empire spice"},
        {"Item Name": "Sapiens", "Category": "Books", "Genre": "History", "Rating": 4.6, "Popularity": 92, "Price": 16.99, "Difficulty Level": "Intermediate", "Tags": "history anthropology science evolution humanity non-fiction cognitive"},

        # --- COURSES (7 items) ---
        {"Item Name": "Python Bootcamp", "Category": "Courses", "Genre": "Programming", "Rating": 4.8, "Popularity": 96, "Price": 19.99, "Difficulty Level": "Beginner", "Tags": "programming python coding web development bootcamp beginner hands-on"},
        {"Item Name": "Machine Learning A-Z", "Category": "Courses", "Genre": "Data Science", "Rating": 4.7, "Popularity": 90, "Price": 24.99, "Difficulty Level": "Intermediate", "Tags": "data-science machine-learning python maths stats tutorial code regression"},
        {"Item Name": "Web Dev Bootcamp", "Category": "Courses", "Genre": "Programming", "Rating": 4.6, "Popularity": 93, "Price": 19.99, "Difficulty Level": "Beginner", "Tags": "programming web-development html css javascript react database tutorial"},
        {"Item Name": "SQL Mastery", "Category": "Courses", "Genre": "Database", "Rating": 4.5, "Popularity": 87, "Price": 14.99, "Difficulty Level": "Beginner", "Tags": "database sql queries postgresql coding database-design data-analysis"},
        {"Item Name": "AI for Everyone", "Category": "Courses", "Genre": "Artificial Intelligence", "Rating": 4.8, "Popularity": 89, "Price": 49.99, "Difficulty Level": "Beginner", "Tags": "artificial-intelligence tech business overview neural-networks future society"},
        {"Item Name": "Java Programming", "Category": "Courses", "Genre": "Programming", "Rating": 4.4, "Popularity": 82, "Price": 19.99, "Difficulty Level": "Intermediate", "Tags": "programming coding java object-oriented software engineering structures"},
        {"Item Name": "Prompt Engineering", "Category": "Courses", "Genre": "Artificial Intelligence", "Rating": 4.5, "Popularity": 91, "Price": 9.99, "Difficulty Level": "Beginner", "Tags": "artificial-intelligence generative-ai chatgpt prompting llm tech guidelines"},

        # --- GAMES (7 items) ---
        {"Item Name": "Portal 2", "Category": "Games", "Genre": "Puzzle", "Rating": 4.9, "Popularity": 95, "Price": 9.99, "Difficulty Level": "Intermediate", "Tags": "puzzle co-op comedy sci-fi first-person classic valve portal"},
        {"Item Name": "The Witcher 3", "Category": "Games", "Genre": "RPG", "Rating": 4.8, "Popularity": 98, "Price": 39.99, "Difficulty Level": "Advanced", "Tags": "rpg open-world fantasy story-rich adventure action geralt monsters"},
        {"Item Name": "Minecraft", "Category": "Games", "Genre": "Sandbox", "Rating": 4.7, "Popularity": 99, "Price": 26.95, "Difficulty Level": "Beginner", "Tags": "sandbox survival crafting multiplayer building creative family pixel"},
        {"Item Name": "Hades", "Category": "Games", "Genre": "Rogue-like", "Rating": 4.8, "Popularity": 94, "Price": 24.99, "Difficulty Level": "Intermediate", "Tags": "rogue-like action mythology greek hack-and-slash indie soundtrack story"},
        {"Item Name": "Celeste", "Category": "Games", "Genre": "Platformer", "Rating": 4.6, "Popularity": 88, "Price": 19.99, "Difficulty Level": "Advanced", "Tags": "platformer indie pixel-art difficult emotional precision story mountain"},
        {"Item Name": "Elden Ring", "Category": "Games", "Genre": "RPG", "Rating": 4.8, "Popularity": 97, "Price": 59.99, "Difficulty Level": "Advanced", "Tags": "rpg dark-fantasy difficult open-world action boss-fights multiplayer souls"},
        {"Item Name": "Tetris Effect", "Category": "Games", "Genre": "Puzzle", "Rating": 4.5, "Popularity": 84, "Price": 39.99, "Difficulty Level": "Beginner", "Tags": "puzzle classic music visual spatial hypnotic relax electronic vr"},

        # --- MUSIC (7 items) ---
        {"Item Name": "Dark Side of the Moon", "Category": "Music", "Genre": "Rock", "Rating": 4.9, "Popularity": 94, "Price": 9.99, "Difficulty Level": "Beginner", "Tags": "rock classic progressive-rock vinyl pink-floyd psychedelic conceptual"},
        {"Item Name": "Kind of Blue", "Category": "Music", "Genre": "Jazz", "Rating": 4.8, "Popularity": 86, "Price": 11.99, "Difficulty Level": "Beginner", "Tags": "jazz classic trumpet miles-davis instrumental relax smooth session"},
        {"Item Name": "Abbey Road", "Category": "Music", "Genre": "Rock", "Rating": 4.9, "Popularity": 93, "Price": 12.99, "Difficulty Level": "Beginner", "Tags": "rock classic pop beatles vinyl legendary british abbey-road"},
        {"Item Name": "Random Access Memories", "Category": "Music", "Genre": "Electronic", "Rating": 4.7, "Popularity": 91, "Price": 14.99, "Difficulty Level": "Beginner", "Tags": "electronic synth-pop funk daft-punk dance party production disco"},
        {"Item Name": "Discovery", "Category": "Music", "Genre": "Electronic", "Rating": 4.8, "Popularity": 89, "Price": 13.99, "Difficulty Level": "Beginner", "Tags": "electronic house daft-punk anime visual dance classic beat french-touch"},
        {"Item Name": "Thriller", "Category": "Music", "Genre": "Pop", "Rating": 4.9, "Popularity": 95, "Price": 9.99, "Difficulty Level": "Beginner", "Tags": "pop classic dance michael-jackson 80s vinyl hit-album record pop-king"},
        {"Item Name": "Blue Train", "Category": "Music", "Genre": "Jazz", "Rating": 4.6, "Popularity": 80, "Price": 10.99, "Difficulty Level": "Beginner", "Tags": "jazz classic saxophone john-coltrane instrumental improvisational hard-bop"}
    ]
    return pd.DataFrame(data)

# 2. DATA SUMMARY AND EDA


def display_dataset_summary(df: pd.DataFrame):
    """
    Displays core dataset statistics, information, shape, and structure.
    """
    print("\n" + "=" * 50)
    print("               DATASET SUMMARY")
    print("=" * 50)
    
    print("\n1. First 5 Rows of the Dataset:")
    print(df.head().to_string(index=False))
    
    print("\n2. Dataset Shape:")
    print(f"   Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    
    print("\n3. Dataset Information:")
    df.info()
    
    print("\n4. Summary Statistics (Numeric Columns):")
    print(df.describe())
    
    print("\n5. Missing Values Count per Column:")
    print(df.isnull().sum())
    
    print("\n6. Category Distribution:")
    category_counts = df['Category'].value_counts()
    for cat, val in category_counts.items():
        print(f"   - {cat}: {val} items")
    print("=" * 50 + "\n")


# 3. VISUALIZATIONS GENERATOR

def generate_static_charts(df: pd.DataFrame):
    """
    Generates and saves the static visual EDA charts:
    - category_distribution.png
    - rating_distribution.png
    - popularity_chart.png
    """
    print("\n[Visualizations] Generating and saving analytical charts...")

    # Chart 1: Category Distribution
    plt.figure(figsize=(8, 5))
    cat_counts = df['Category'].value_counts()
    sns.barplot(x=cat_counts.index, y=cat_counts.values, palette="viridis", hue=cat_counts.index, legend=False)
    plt.title("Item Distribution by Category", pad=15)
    plt.xlabel("Category")
    plt.ylabel("Number of Items")
    plt.tight_layout()
    plt.savefig('category_distribution.png', dpi=300)
    plt.close()
    print("  -> Saved 'category_distribution.png'")

    # Chart 2: Rating Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Rating'], kde=True, bins=10, color="#3498db")
    plt.title("Distribution of Item Ratings", pad=15)
    plt.xlabel("Rating (1.0 to 5.0)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig('rating_distribution.png', dpi=300)
    plt.close()
    print("  -> Saved 'rating_distribution.png'")

    # Chart 3: Popularity Chart (Top 10 items)
    plt.figure(figsize=(10, 6))
    top_popular = df.sort_values(by="Popularity", ascending=False).head(10)
    sns.barplot(x="Popularity", y="Item Name", data=top_popular, palette="rocket", hue="Item Name", legend=False)
    plt.title("Top 10 Most Popular Items", pad=15)
    plt.xlabel("Popularity Score (1 - 100)")
    plt.ylabel("Item Name")
    plt.tight_layout()
    plt.savefig('popularity_chart.png', dpi=300)
    plt.close()
    print("  -> Saved 'popularity_chart.png'")

def save_recommendation_chart(recommendations_df: pd.DataFrame):
    """
    Generates and saves a dynamic recommendation score bar chart for the top matches.
    - recommendation_scores.png
    """
    if recommendations_df.empty:
        return
        
    plt.figure(figsize=(9, 5))
    # Convert score to percentage representation
    plot_df = recommendations_df.copy()
    plot_df['Confidence (%)'] = plot_df['Recommendation Score'] * 100
    
    colors = sns.color_palette("coolwarm", len(plot_df))
    ax = sns.barplot(
        x="Confidence (%)", 
        y="Item Name", 
        data=plot_df, 
        palette=colors,
        hue="Item Name",
        legend=False
    )
    
    # Add labels showing exact percentages on the bars
    for i, p in enumerate(ax.patches):
        width = p.get_width()
        ax.text(
            width - 8 if width > 15 else width + 1,
            p.get_y() + p.get_height() / 2,
            f"{width:.1f}%",
            va='center', 
            ha='right' if width > 15 else 'left', 
            color='white' if width > 15 else 'black',
            fontweight='bold'
        )
        
    plt.xlim(0, 105)
    plt.title("Top Recommended Items Match Confidence (%)", pad=15)
    plt.xlabel("Recommendation Confidence (%)")
    plt.ylabel("Item Name")
    plt.tight_layout()
    plt.savefig('recommendation_scores.png', dpi=300)
    plt.close()
    print("  -> Updated 'recommendation_scores.png' with your latest preferences!")


# 4. RECOMMENDATION SYSTEM ENGINE


def calculate_recommendation_score(row: pd.Series, pref_category: str, pref_genre: str) -> float:
    """
    Computes a hybrid recommendation score based on weights:
    - 40% Category Match
    - 30% Genre Match
    - 20% Rating (normalized from 1-5 scale to 0-1)
    - 10% Popularity (normalized from 1-100 scale to 0-1)
    
    Formula:
    Score = (0.4 * CatMatch) + (0.3 * GenreMatch) + (0.2 * Rating/5.0) + (0.1 * Pop/100.0)
    """
    cat_match = 1.0 if str(row['Category']).strip().lower() == pref_category.strip().lower() else 0.0
    genre_match = 1.0 if str(row['Genre']).strip().lower() == pref_genre.strip().lower() else 0.0
    rating_norm = float(row['Rating']) / 5.0
    pop_norm = float(row['Popularity']) / 100.0
    
    score = (0.40 * cat_match) + (0.30 * genre_match) + (0.20 * rating_norm) + (0.10 * pop_norm)
    return float(round(score, 4))

def get_rule_recommendations(df: pd.DataFrame, pref_cat: str, pref_genre: str, min_rating: float, max_budget: float) -> pd.DataFrame:
    """
    Filters the dataset by user constraints and sorts matches based on computed hybrid scores.
    If no exact matches fit the criteria, falls back to recommending the closest items.
    """
    # Create working copy
    working_df = df.copy()
    
    # Calculate score for every item based on user's preference
    working_df['Recommendation Score'] = working_df.apply(
        lambda r: calculate_recommendation_score(r, pref_cat, pref_genre), axis=1
    )
    
    # Attempt strict match filtering first
    filtered_df = working_df[
        (working_df['Category'].str.lower() == pref_cat.lower()) &
        (working_df['Genre'].str.lower() == pref_genre.lower()) &
        (working_df['Rating'] >= min_rating) &
        (working_df['Price'] <= max_budget)
    ].copy()
    
    if not filtered_df.empty:
        # Sort and return top 5 exact matches
        final_recs = filtered_df.sort_values(by="Recommendation Score", ascending=False).head(5)
        print("\n[System Info] Found exact matches fitting all your search filters!")
        return final_recs, False
        
    # --- FALLBACK LOGIC (No exact match) ---
    print("\n[System Info] No items match your criteria exactly. Searching for closest alternatives...")
    
    # Strategy 1: Relax Genre constraint, keep Category, Rating, Budget
    step1_df = working_df[
        (working_df['Category'].str.lower() == pref_cat.lower()) &
        (working_df['Rating'] >= min_rating) &
        (working_df['Price'] <= max_budget)
    ].copy()
    
    if not step1_df.empty:
        final_recs = step1_df.sort_values(by="Recommendation Score", ascending=False).head(5)
        print("  -> (Strategy: Category, Rating and Price match. Recommending alternative genres.)")
        return final_recs, True

    # Strategy 2: Relax Genre and Rating, keep Category, Budget
    step2_df = working_df[
        (working_df['Category'].str.lower() == pref_cat.lower()) &
        (working_df['Price'] <= max_budget)
    ].copy()
    
    if not step2_df.empty:
        final_recs = step2_df.sort_values(by="Recommendation Score", ascending=False).head(5)
        print("  -> (Strategy: Category and Budget match. Recommending items regardless of genre or rating constraints.)")
        return final_recs, True

    # Strategy 3: Relax Category, Genre, and Rating, keep Budget
    step3_df = working_df[working_df['Price'] <= max_budget].copy()
    
    if not step3_df.empty:
        final_recs = step3_df.sort_values(by="Recommendation Score", ascending=False).head(5)
        print("  -> (Strategy: Budget match only. Finding best items across all categories that fit your budget.)")
        return final_recs, True

    # Strategy 4: Full fallback. Return the top overall score matches in the entire dataset (ignores budget)
    print("  -> (Strategy: All filters relaxed. Recommending closest matches by rating, category/genre relevance, and popularity.)")
    final_recs = working_df.sort_values(by="Recommendation Score", ascending=False).head(5)
    return final_recs, True

# 5. SIMILARITY ENGINE (TF-IDF + COSINE)

class SimilarityEngine:
    """
    Initializes TF-IDF representations for the dataset tags and computes Cosine Similarity.
    Allows queries to retrieve the top 5 most similar items for any item in the dataset.
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df
        # Initialize Vectorizer
        self.vectorizer = TfidfVectorizer(stop_words='english')
        # Generate representation matrix
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['Tags'])
        # Compute Cosine Similarity Matrix
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def get_similar_items(self, item_name: str) -> pd.DataFrame:
        """
        Retrieves the 5 most similar items to the requested item.
        Handles case-insensitive matches and suggestions if the item is not found.
        """
        # Find exact case-insensitive match
        names_lower = self.df['Item Name'].str.lower()
        match_idx = names_lower[names_lower == item_name.lower()].index
        
        if len(match_idx) == 0:
            # Fuzzy match suggestions using difflib
            all_names = self.df['Item Name'].tolist()
            suggestions = difflib.get_close_matches(item_name, all_names, n=3, cutoff=0.3)
            return pd.DataFrame(), suggestions
            
        idx = match_idx[0]
        
        # Get pairwise similarity scores for the chosen item
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        
        # Sort items based on similarity score (descending)
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Select top items, skipping index 0 (which is the queried item itself)
        top_similar_indices = []
        top_scores = []
        
        for item_idx, score in similarity_scores:
            if item_idx != idx:
                top_similar_indices.append(item_idx)
                top_scores.append(score)
            if len(top_similar_indices) == 5:
                break
                
        # Return dataframe of recommendations
        similar_items = self.df.iloc[top_similar_indices].copy()
        similar_items['Cosine Similarity'] = top_scores
        return similar_items, []


# 6. USER INTERFACE AND CLI ENGINE

def get_float_input(prompt: str, min_val: float = None, max_val: float = None, default: float = None) -> float:
    """
    Prompts user for float input, validating constraints. Allows default return if empty.
    """
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            if default is not None:
                return default
            print("[Input Error] Input cannot be empty. Please enter a valid number.")
            continue
        try:
            val = float(user_input)
            if min_val is not None and val < min_val:
                print(f"[Input Error] Value must be at least {min_val}.")
                continue
            if max_val is not None and val > max_val:
                print(f"[Input Error] Value must be at most {max_val}.")
                continue
            return val
        except ValueError:
            print("[Input Error] Invalid number. Please enter a valid decimal number.")

def display_recs_table(recs: pd.DataFrame, explanation_needed: bool = False, original_pref: dict = None):
    """
    Prints a formatted, highly aligned table of recommendations including confidence and explanation.
    """
    print("\n" + "=" * 80)
    print("                     TOP RECOMMENDED ITEMS FOR YOU")
    print("=" * 80)
    header = f"{'Item Name':<25} | {'Category':<10} | {'Genre':<12} | {'Rating':<6} | {'Price':<8} | {'Confidence':<10}"
    print(header)
    print("-" * 80)
    
    for idx, row in recs.iterrows():
        conf_pct = row['Recommendation Score'] * 100
        row_str = f"{row['Item Name']:<25} | {row['Category']:<10} | {row['Genre']:<12} | {row['Rating']:<6.1f} | ${row['Price']:<7.2f} | {conf_pct:>8.1f}%"
        print(row_str)
        
        # If fallback, print a helpful explanation of why this item was selected
        if explanation_needed and original_pref:
            reasons = []
            if row['Category'].lower() == original_pref['cat'].lower():
                reasons.append("matches your category preference")
            if row['Genre'].lower() == original_pref['genre'].lower():
                reasons.append("matches your genre preference")
            if row['Rating'] >= original_pref['rating']:
                reasons.append("fits minimum rating expectation")
            if row['Price'] <= original_pref['budget']:
                reasons.append("fits your budget constraint")
            reasons.append(f"has high rating ({row['Rating']}/5) and popularity ({row['Popularity']}/100)")
            
            explanation_line = f"   -> Rationale: Selected because it " + ", and ".join(reasons[:3]) + "."
            print(explanation_line)
            
    print("=" * 80 + "\n")

def menu_recommend_by_preferences(df: pd.DataFrame):
    """
    Menu Option 1: Prompts user for preferences, processes rule-based matching,
    displays results, and saves the score visualization chart.
    """
    print("\n--- RECOMMEND BY PREFERENCES ---")
    
    # 1. Category Input
    categories = df['Category'].unique()
    print(f"Available categories: {', '.join(categories)}")
    while True:
        cat_input = input("Which category do you like? ").strip()
        matched_cats = [c for c in categories if c.lower() == cat_input.lower()]
        if matched_cats:
            category = matched_cats[0]
            break
        print(f"[Input Error] Category not found. Please select from: {', '.join(categories)}")
        
    # 2. Genre Input
    genres_in_cat = df[df['Category'] == category]['Genre'].unique()
    print(f"Available genres in '{category}': {', '.join(genres_in_cat)}")
    genre = input("Preferred genre? ").strip()
    # Case-insensitive alignment
    genre_matched = [g for g in genres_in_cat if g.lower() == genre.lower()]
    if genre_matched:
        genre = genre_matched[0]
    else:
        # If they type a genre not in this category, we accept it but warn them it's an alternative
        genre = genre.title()

    # 3. Rating Input
    min_rating = get_float_input("Minimum rating (1.0 to 5.0, default 0.0)? ", min_val=0.0, max_val=5.0, default=0.0)
    
    # 4. Budget Input
    max_budget = get_float_input("Maximum budget ($0.0 to $1000.0, default no limit)? ", min_val=0.0, max_val=1000.0, default=999999.0)

    # Calculate Recommendations
    recs, is_fallback = get_rule_recommendations(df, category, genre, min_rating, max_budget)
    
    if recs.empty:
        # Extreme fallback: random recommendation from database
        print("\n[System Warning] Absolutely no items found matching any criteria! Offering a random choice:")
        random_item = df.sample(n=1)
        random_item['Recommendation Score'] = 0.1  # flat baseline
        display_recs_table(random_item, explanation_needed=True, original_pref={'cat': category, 'genre': genre, 'rating': min_rating, 'budget': max_budget})
        save_recommendation_chart(random_item)
    else:
        display_recs_table(recs, explanation_needed=is_fallback, original_pref={'cat': category, 'genre': genre, 'rating': min_rating, 'budget': max_budget})
        save_recommendation_chart(recs)

def menu_recommend_similar_items(similarity_engine: SimilarityEngine):
    """
    Menu Option 2: Content-based similarity recommendation based on TF-IDF + Cosine Similarity.
    """
    print("\n--- RECOMMEND SIMILAR ITEMS ---")
    item_name = input("Enter an item name from the dataset: ").strip()
    if not item_name:
        print("[System Info] Item name cannot be empty.")
        return
        
    recs, suggestions = similarity_engine.get_similar_items(item_name)
    
    if not recs.empty:
        print("\n" + "=" * 80)
        print(f"             TOP 5 ITEMS SIMILAR TO '{item_name.upper()}' (Content-Based Matching)")
        print("=" * 80)
        header = f"{'Item Name':<25} | {'Category':<10} | {'Genre':<12} | {'Rating':<6} | {'Cosine Sim':<10}"
        print(header)
        print("-" * 80)
        for idx, row in recs.iterrows():
            print(f"{row['Item Name']:<25} | {row['Category']:<10} | {row['Genre']:<12} | {row['Rating']:<6.1f} | {row['Cosine Similarity']:>10.3f}")
        print("=" * 80 + "\n")
    else:
        print(f"\n[System Info] Item '{item_name}' was not found in the dataset.")
        if suggestions:
            print(f"Did you mean: {', '.join(suggestions)}?")
        else:
            print("Please check the spelling and try again (you can list the dataset first).")

def menu_search_items(df: pd.DataFrame):
    """
    Bonus Menu Option: Allows search by item name, showing matches and ratings.
    """
    print("\n--- SEARCH ITEMS BY NAME ---")
    query = input("Enter keyword to search for items: ").strip()
    if not query:
        print("[System Info] Search term cannot be empty.")
        return
        
    # Find matching items containing substring
    matches = df[df['Item Name'].str.lower().str.contains(query.lower())]
    
    if not matches.empty:
        print(f"\nFound {len(matches)} matching item(s):")
        print("-" * 70)
        print(f"{'Item Name':<25} | {'Category':<10} | {'Genre':<12} | {'Rating':<6} | {'Price':<8}")
        print("-" * 70)
        for idx, row in matches.iterrows():
            print(f"{row['Item Name']:<25} | {row['Category']:<10} | {row['Genre']:<12} | {row['Rating']:<6.1f} | ${row['Price']:<7.2f}")
        print("-" * 70)
    else:
        print(f"[System Info] No items found containing '{query}'.")

def main():
    """
    Main controller loop of the CLI application.
    """
    # 1. Initialize dataset
    df = create_sample_dataset()
    
    # 2. Build visualizations
    generate_static_charts(df)
    
    # 3. Initialize Similarity Engine
    sim_engine = SimilarityEngine(df)
    
    # 4. Main interaction loop
    while True:
        print("\n=================================")
        print("    AI RECOMMENDATION SYSTEM")
        print("=================================")
        print("1. Recommend by Preferences")
        print("2. Recommend Similar Items")
        print("3. Show Dataset Summary")
        print("4. Search Items by Name (Bonus)")
        print("5. Exit")
        print("=================================")
        
        choice = input("Enter choice (1-5): ").strip()
        
        if choice == "1":
            menu_recommend_by_preferences(df)
        elif choice == "2":
            menu_recommend_similar_items(sim_engine)
        elif choice == "3":
            display_dataset_summary(df)
        elif choice == "4":
            menu_search_items(df)
        elif choice == "5":
            print("\nThank you for using the AI Recommendation System. Goodbye!")
            break
        else:
            print("\n[Input Error] Invalid option. Please select a number from 1 to 5.")

if __name__ == "__main__":
    main()

#                      EDUCATIONAL DOCUMENTATION & GUIDE
"""
EDUCATIONAL GUIDE: RECONSTRUCTING RECOMMENDATION LOGIC
------------------------------------------------------

1. WHAT IS A RECOMMENDATION SYSTEM?
A recommendation system is an information filtering system that predicts user preference 
or rating for a given item. It helps users discover new, relevant items (such as movies, 
books, courses, or products) from a large pool of content, thereby personalizing their experience.

2. RULE-BASED VS. CONTENT-BASED RECOMMENDATION
- Rule-Based Recommendations:
  These rely on hardcoded logical criteria, constraints, and business rules. For example: 
  "If the user wants a Movie, filter out everything that is not a movie, and ensure price is 
  below $15." Rule-based approaches are simple to implement, highly interpretable, and do 
  not require complex models. However, they lack flexibility, cannot easily adapt to complex 
  user patterns, and break if criteria are too strict (producing zero recommendations).

- Content-Based Recommendations:
  These suggest items that are similar to items the user has liked in the past. It focuses 
  on the features/descriptors of items (such as category, genre, tags, or text description). 
  It utilizes vector representations to calculate mathematical similarity between products, 
  ensuring recommendations are based on intrinsic item properties rather than generic rules.

3. WHAT IS COSINE SIMILARITY?
Cosine similarity is a mathematical metric used to measure how similar two vectors are. 
It calculates the cosine of the angle between them in a multi-dimensional space.
- The formula is:
  Cosine Similarity = (A • B) / (||A|| * ||B||)
- Value Range:
  Between 0.0 (perpendicular, completely dissimilar) and 1.0 (pointing in the exact same 
  direction, identical in text/profile).
In our project, we map item tags to numeric vectors and use Cosine Similarity to find which 
products share the closest word vectors.

4. WHAT IS TF-IDF?
TF-IDF stands for Term Frequency-Inverse Document Frequency. It is a statistical numerical 
method that converts text strings (like tags or item summaries) into vector scores:
- Term Frequency (TF): Measures how frequently a word occurs in a document.
- Inverse Document Frequency (IDF): Measures how unique/important a word is across the whole 
  dataset. Words that appear in almost every item (like "classic" or "the") get low weight, 
  while rare words (like "miyazaki" or "cyberpunk") get higher weight.
TF-IDF ensures that unique tags drive similarity matching instead of generic, common keywords.

5. HOW THE RECOMMENDATION SCORE IS CALCULATED
For every item, we calculate a composite weighted score to rank recommendations:
  Score = 40% * CategoryMatch + 30% * GenreMatch + 20% * (Rating/5.0) + 10% * (Popularity/100.0)

Where:
- CategoryMatch = 1 if item category matches user preferred category, else 0.
- GenreMatch = 1 if item genre matches user preferred genre, else 0.
- Rating/5.0 scales the rating (1-5) to a [0, 1] range.
- Popularity/100.0 scales the popularity (1-100) to a [0, 1] range.

This score acts as a "Confidence Score" (0% to 100%), allowing the system to recommend 
the best fits first.

6. SYSTEM ADVANTAGES AND LIMITATIONS
Advantages:
- Cold Start Friendly: Does not require past user interaction history (unlike collaborative filtering).
- Extremely Fast: Scoring and vector matching run instantaneously on moderate datasets.
- Highly Explainable: The system can explicitly detail why each recommendation was selected.

Limitations:
- No Serendipity: Recommends items very similar to what is requested; users won't discover unexpected genres.
- Tag Dependent: Accuracy relies heavily on high-quality, manual tag engineering.
- Non-Collaborative: Ignores wider community behavior (e.g., "users who bought X also bought Y").
"""
