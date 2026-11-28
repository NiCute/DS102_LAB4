import numpy as np

class SMSVM:
    def __init__(self, C=1.0, kernel='linear', tol=1e-3, max_passes=5, max_iter=100,
                 gamma=1.0, theta_0=0.0, degree=2, threshold=1e-9):
        self.C = C
        self.kernel = kernel
        self.tol = tol
        self.max_passes = max_passes
        self.max_iter = max_iter
        self.gamma = gamma
        self.theta_0 = theta_0
        self.degree = degree
        self.threshold = threshold
        self.alpha = None
        self.b = 0.0
        self.X_sv = None
        self.y_sv = None
        self.alpha_sv = None
        self.X_train = None
        self.y_train = None

    def _kernel(self, X1, X2):
        if self.kernel == 'linear':
            return np.dot(X1, X2.T)
        return (self.gamma * np.dot(X1, X2.T) + self.theta_0) ** self.degree

    def fit(self, X, y):
        y = np.where(y <= 0, -1.0, 1.0)
        n_samples = X.shape[0]

        self.X_train = X
        self.y_train = y
        self.alpha = np.zeros(n_samples)
        self.b = 0.0

        K = self._kernel(X, X)

        passes = 0
        it = 0

        while passes < self.max_passes and it < self.max_iter:
            num_changed = 0
            for i in range(n_samples):
                f_i = np.dot(self.alpha * y, K[i]) + self.b
                Ei = f_i - y[i]

                if (y[i] * Ei < -self.tol and self.alpha[i] < self.C) or (y[i] * Ei > self.tol and self.alpha[i] > 0):
                    j = np.random.randint(0, n_samples - 1)
                    if j >= i:
                        j += 1

                    f_j = np.dot(self.alpha * y, K[j]) + self.b
                    Ej = f_j - y[j]

                    alpha_i_old = self.alpha[i]
                    alpha_j_old = self.alpha[j]

                    if y[i] != y[j]:
                        L = max(0.0, alpha_j_old - alpha_i_old)
                        H = min(self.C, self.C + alpha_j_old - alpha_i_old)
                    else:
                        L = max(0.0, alpha_i_old + alpha_j_old - self.C)
                        H = min(self.C, alpha_i_old + alpha_j_old)

                    if L == H:
                        continue

                    eta = K[i, i] + K[j, j] - 2 * K[i, j]
                    if eta <= 0:
                        continue

                    self.alpha[j] = alpha_j_old + y[j] * (Ei - Ej) / eta
                    if self.alpha[j] > H:
                        self.alpha[j] = H
                    elif self.alpha[j] < L:
                        self.alpha[j] = L

                    if abs(self.alpha[j] - alpha_j_old) < 1e-9:
                        continue

                    self.alpha[i] = alpha_i_old + y[i] * y[j] * (alpha_j_old - self.alpha[j])

                    b1 = self.b - Ei - y[i] * (self.alpha[i] - alpha_i_old) * K[i, i] - y[j] * (self.alpha[j] - alpha_j_old) * K[i, j]
                    b2 = self.b - Ej - y[i] * (self.alpha[i] - alpha_i_old) * K[i, j] - y[j] * (self.alpha[j] - alpha_j_old) * K[j, j]

                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = 0.5 * (b1 + b2)

                    num_changed += 1

            if num_changed == 0:
                passes += 1
            else:
                passes = 0
            it += 1

        sv_idx = np.where(self.alpha > self.threshold)[0]
        self.X_sv = X[sv_idx]
        self.y_sv = y[sv_idx]
        self.alpha_sv = self.alpha[sv_idx]

    def decision_function(self, X):
        if self.X_sv is None or len(self.alpha_sv) == 0:
            K = self._kernel(X, self.X_train)
            return np.dot(K, self.alpha * self.y_train) + self.b
        K = self._kernel(X, self.X_sv)
        return np.dot(K, self.alpha_sv * self.y_sv) + self.b

    def predict(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, -1)
