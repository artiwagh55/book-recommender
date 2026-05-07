from sklearn.metrics import precision_score, recall_score

def evaluate_recommendations(predicted, actual):
    """
    Calculate Precision@K and Recall@K
    """
    # Precision = Relevant recommended / Total recommended
    # Recall = Relevant recommended / Total relevant
    
    precision = len(set(predicted) & set(actual)) / len(predicted) if predicted else 0
    recall = len(set(predicted) & set(actual)) / len(actual) if actual else 0
    
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1-Score: {2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0:.2f}")

# Example usage
# evaluate_recommendations(["Book A", "Book B"], ["Book A", "Book C"])