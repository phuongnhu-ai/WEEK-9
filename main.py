import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download the Reuters dataset from NLTK and load it
nltk.download('reuters')
from nltk.corpus import reuters

# print the number of documents and categories in the Reuters dataset
print(f"Number of documents: {len(reuters.fileids())}")
print(f"Number of categories: {len(reuters.categories())}")

# print all the categories in the Reuters dataset
print("Categories in the Reuters dataset:")
print(reuters.categories())

#data preparation
categories = ['crude', 'grain', 'trade']
documents = []
labels = []
for category in categories:
    for fileid in reuters.fileids(category):
        documents.append(reuters.raw(fileid))
        labels.append(category)
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(documents, labels, test_size=0.2, random_state=42)

# text vectorization using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# model training and prediction
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)
# evaluation
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# visualization of confusion matrix
confusion_matrix = confusion_matrix(y_test, y_pred, labels=categories)
print("Confusion Matrix:")
print("=================================")
print(confusion_matrix)
print("\n")

# heatmap visualization
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix Heatmap')
plt.show()
