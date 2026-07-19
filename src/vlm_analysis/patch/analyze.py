from global_geom import run_token_level_analysis
from local_geom import knn_overlap, plot_knn, show_high_stability, show_low_stability
from helpers import construct_df


def run_patch_analysis(ds, enc_patch, proj_patch, T, N, D_enc, D_proj, ds_name, model_name, batch_size=32, drop_cls=True, aya=False):
    run_token_level_analysis(enc_patch, model=model_name, ds=ds_name, drop_cls=drop_cls, aya=aya)
    run_token_level_analysis(proj_patch, model=model_name, ds=ds_name, drop_cls=drop_cls, aya=aya)

    k = round((T-1) * 0.1)
    ol_mean, ol_var = knn_overlap(enc_patch, proj_patch, k=k, batch_size=batch_size, drop_cls=drop_cls)

    df = construct_df(ol_mean, ol_var, T=T, k=k)

    plot_knn(df, k=k, ds=ds_name, model=model_name, bins=50, xlim=None)
    plot_knn(df, k=k, ds=ds_name, model=model_name, bins=50, xlim=(0.45, 0.95))

    show_low_stability(ds, df)
    show_high_stability(ds, df)
