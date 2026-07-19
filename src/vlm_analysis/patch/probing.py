from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from helpers import mean_pool, l2_normalize


def per_class_acc(y, preds):
    cm = confusion_matrix(y, preds)
    return cm.diagonal() / cm.sum(axis=1)

def linear_probe(X, labels):
    """Линейный классификатор домена."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.3, stratify=labels, random_state=SEED
    )
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    acc_class = per_class_acc(y_test, preds)
    return acc, acc_class

def fisher_ratio(X, labels):
    """Fisher ratio для N классов."""
    classes = np.unique(labels)
    mean_total = X.mean(axis=0)
    Sb = 0; Sw = 0
    for c in classes:
        Xc = X[labels == c]
        mean_c = Xc.mean(axis=0)
        Sb += len(Xc) * np.sum((mean_c - mean_total)**2)
        Sw += np.sum((Xc - mean_c)**2)
    return Sb / (Sw + 1e-8)

def construct_metrics_df(enc, proj, labels, df, drop_cls):
    pre_pool = mean_pool(enc, drop_cls)
    post_pool = mean_pool(proj, drop_cls)
    pre_pool_norm = l2_normalize(pre_pool)
    post_pool_norm = l2_normalize(post_pool)

    pre_pool_norm_acc = linear_probe(pre_pool_norm, labels)

    print('Pre-projector normalized linear probing accuracy:', pre_pool_norm_acc[0])
    df['pre_proj norm'] = pre_pool_norm_acc[1]

    post_pool_norm_acc = linear_probe(post_pool_norm, labels)

    print('Post-projector normalized linear probing accuracy:', post_pool_norm_acc[0])
    df['post_proj norm'] = post_pool_norm_acc[1]

    pre_pool_acc = linear_probe(pre_pool, labels)

    print('Pre-projector unnormalized linear probing accuracy:', pre_pool_acc[0])
    df['pre_proj unnorm'] = pre_pool_acc[1]

    pre_pool_acc = linear_probe(post_pool, labels)

    print('Post-projector unnormalized linear probing accuracy:', pre_pool_acc[0])
    df['post_proj unnorm'] = pre_pool_acc[1]

    df['norm diff pre/post'] = df['pre_proj norm'] - df['post_proj norm']
    df['unnorm diff pre/post'] = df['pre_proj unnorm'] - df['post_proj unnorm']

    return df

