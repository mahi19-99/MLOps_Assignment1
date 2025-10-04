from misc import load_data, get_features_target, split_data, preprocess_fit_transform, train_model, evaluate_model
from sklearn.tree import DecisionTreeRegressor

def main():
    df = load_data()
    X, y = get_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, X_test_s, _ = preprocess_fit_transform(X_train, X_test)

    model = DecisionTreeRegressor(random_state=42)
    trained = train_model(model, X_train_s, y_train)
    mse = evaluate_model(trained, X_test_s, y_test)
    print(f"DecisionTreeRegressor Test MSE: {mse:.6f}")

if __name__ == "__main__":
    main()
