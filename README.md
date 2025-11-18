# Neural Network Implementation

## Overview

Implement a feedforward neural network from scratch using only NumPy. Your goal is to create a binary classification model that predicts customer churn from structured customer data, reinforcing hands-on principles from neural network lessons.

## Problem Statement

Your task is to build a customer churn prediction system for an e-commerce platform. The dataset contains 1,000 customers described by five features:
- Account age (months)
- Purchase frequency (orders/month)
- Average order value (USD)
- Support ticket count
- Days since last purchase

Your neural network must predict whether a customer will churn (leave) in the next 30 days (1 = churn, 0 = retention).

## Files to Implement
- `src/neural_network.py`: Main neural network class with forward and backward methods
- `src/trainer.py`: Training loop, optimization, and early stopping
- `src/utils.py`: Helper functions for evaluation metrics and preprocessing

## Success Criteria
Your implementation will be evaluated on these criteria:
- **Forward propagation**: Network produces valid predictions
- **Backpropagation**: Gradients are computed correctly
- **Training convergence**: Loss decreases over epochs
- **Accuracy**: Achieves >75% accuracy on the test set
- **Code quality**: Clean, readable, and well-documented

## Time Limit
25 minutes

## Dataset
The challenge uses a **constant customer churn dataset** located in `data/customer_churn.csv`. This ensures all candidates work with identical data for fair evaluation.

**Dataset Features:**
- `account_age`: Customer account age in months
- `purchase_frequency`: Average orders per month
- `avg_order_value`: Average order value in dollars
- `support_tickets`: Number of support tickets
- `days_since_last_purchase`: Days since last purchase
- `churn`: Target variable (1 = churned, 0 = retained)
