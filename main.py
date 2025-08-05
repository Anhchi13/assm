# app.py
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn import tree

# Cài đặt cấu hình
st.set_page_config(page_title="Customer Satisfaction Dashboard", layout="wide")
sns.set(style="whitegrid", palette="pastel")
plt.rcParams["figure.figsize"] = (8, 5)

st.title("📊 Customer Satisfaction Analysis and Prediction")

# Đọc dữ liệu
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df.drop(columns=['Unnamed: 0', 'id'], inplace=True, errors='ignore')
    df['satisfaction'] = df['satisfaction'].apply(lambda x: 1 if x == 'satisfied' else 0)
    return df

train = load_data()

# Tab hiển thị dữ liệu
with st.expander("📋 Xem dữ liệu thô"):
    st.dataframe(train.head())

# --- Phân tích dữ liệu ---
st.header("📈 Khám phá dữ liệu")

# Biểu đồ phân bố mức độ hài lòng
st.subheader("Biểu đồ phân bố mức độ hài lòng")
fig1, ax1 = plt.subplots()
sns.countplot(x='satisfaction', data=train, palette='Set2', ax=ax1)
ax1.set_title('Mức độ hài lòng của khách hàng')
ax1.set_xlabel('Satisfaction (0 = Không hài lòng, 1 = Hài lòng)')
ax1.set_ylabel('Số lượng khách')
st.pyplot(fig1)

# So sánh theo giới tính
st.subheader("So sánh sự hài lòng giữa nam và nữ")
fig2, ax2 = plt.subplots()
sns.countplot(x='Gender', hue='satisfaction', data=train, palette='coolwarm', ax=ax2)
ax2.set_title('So sánh hài lòng giữa nam và nữ')
ax2.set_xlabel('Giới tính')
ax2.set_ylabel('Số lượng khách')
ax2.legend(title='Satisfaction', labels=['Không hài lòng', 'Hài lòng'])
st.pyplot(fig2)

# Độ tuổi và mức độ hài lòng
st.subheader("Phân tích độ tuổi theo mức độ hài lòng")
fig3, ax3 = plt.subplots()
sns.boxplot(x='satisfaction', y='Age', data=train, palette='Set3', ax=ax3)
ax3.set_title('Tuổi khách hàng theo mức độ hài lòng')
st.pyplot(fig3)

# Loại chuyến đi và tuổi
st.subheader("Loại chuyến đi và độ tuổi theo mức độ hài lòng")
fig4, ax4 = plt.subplots()
sns.violinplot(x='Type of Travel', y='Age', hue='satisfaction', data=train, split=True, palette='muted', ax=ax4)
ax4.set_title('Loại chuyến đi và tuổi theo mức độ hài lòng')
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=15)
st.pyplot(fig4)

# Ma trận tương quan
st.subheader("Ma trận tương quan giữa các đặc trưng số")
fig5, ax5 = plt.subplots()
numeric_df = train.select_dtypes(include='number')
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax5)
st.pyplot(fig5)

# --- Huấn luyện mô hình ---
st.header("🧠 Mô hình dự đoán sự hài lòng")

# Mã hóa dữ liệu
df_model = train.copy()
for col in df_model.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])

# Tách dữ liệu
X = df_model.drop('satisfaction', axis=1)
y = df_model['satisfaction']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Huấn luyện mô hình
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Dự đoán
y_pred = model.predict(X_test)

# Hiển thị kết quả
st.subheader("Kết quả đánh giá mô hình")
st.text("Confusion Matrix:")
st.text(confusion_matrix(y_test, y_pred))
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))
st.text(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")

# Vẽ cây quyết định
st.subheader("Cây quyết định (Decision Tree Visualization)")
fig6 = plt.figure(figsize=(20, 10))
tree.plot_tree(model, feature_names=X.columns, class_names=["Not Satisfied", "Satisfied"], filled=True)
st.pyplot(fig6)

