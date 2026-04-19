import numpy as np
from sklearn.linear_model import LinearRegression


def vinnikov_function(vza):
    return 1 - np.cos(vza)


def vinnikov_model(data, A=-1):
    A_ = -np.exp(A)
    vza_S3, vza_val = np.radians(data[0]), np.radians(data[2])
    kernel_s3 = vinnikov_function(vza_S3)
    kernel_val = vinnikov_function(vza_val)
    return A_ * (kernel_s3 - kernel_val)


def rl_function(vza, sza, raa, k):
    f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
    f_n = np.tan(sza)
    result = (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))
    result[sza >= np.pi / 2] = 0
    return result


def rl_model(data, k=0.1 , B=1):
    def kernel(vza, sza, raa, k):
        f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
        f_n = np.tan(sza)
        result = (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))
        result[sza >= np.pi / 2] = 0
        return result
    B_ =  np.exp(B)
    k_ = 10 ** (-12) + np.exp(k)

    vza_S3, vza_val = np.radians(data[0]), np.radians(data[2])
    vaa_S3, vaa_val = np.radians(data[1]), np.radians(data[3])
    sza_S3, sza_val = np.radians(data[4]), np.radians(data[6])
    saa_S3, saa_val = np.radians(data[5]), np.radians(data[7])

    raa_S3 = np.abs(vaa_S3 - saa_S3)
    raa_val = np.abs(vaa_val - saa_val)

    kernel_S3 = kernel(vza_S3, sza_S3, raa_S3, k_)
    kernel_val = kernel(vza_val, sza_val, raa_val, k_)
    return B_ * (kernel_S3 - kernel_val)


def linear_fit_parameters(delta_LST, gap_effect_delta, hotspot_effect_delta):
    X = np.column_stack([gap_effect_delta, hotspot_effect_delta])
    y = delta_LST

    reg = LinearRegression(fit_intercept=False)
    reg.fit(X, y)
    A, B = reg.coef_

    # print the R^2 value of the linear regression
    r_squared = reg.score(X, y)
    print(f"R^2 value of the linear regression: {r_squared:.4f}")

    # print the uncertainty of the coefficients A and B
    y_pred = reg.predict(X)
    residuals = y - y_pred
    dof = len(y) - X.shape[1]  # degrees of freedom
    residual_std_error = np.sqrt(np.sum(residuals**2) / dof)
    XTX_inv = np.linalg.inv(X.T @ X)
    coef_std_error = np.sqrt(np.diag(XTX_inv)) * residual_std_error
    print(f"Uncertainty of coefficient A: {coef_std_error[0]:.4f}")
    print(f"Uncertainty of coefficient B: {coef_std_error[1]:.4f}")

    return A, B


def get_linear_kdm_parameters(lst_s3, lst_val, vza_s3, vza_val, vaa_s3, vaa_val, sza_s3, sza_val, saa_s3, saa_val, k=0.0001):
    delta_LST = lst_s3 - lst_val

    gap_effect_s3 = vinnikov_function(np.radians(vza_s3))
    gap_effect_val = vinnikov_function(np.radians(vza_val))

    hotspot_effect_s3 = rl_function(np.radians(vza_s3), np.radians(sza_s3), np.radians(np.abs(vaa_s3 - saa_s3)), k)
    hotspot_effect_val = rl_function(np.radians(vza_val), np.radians(sza_val), np.radians(np.abs(vaa_val - saa_val)), k)

    gap_effect_delta = gap_effect_s3 - gap_effect_val
    hotspot_effect_delta = hotspot_effect_s3 - hotspot_effect_val
    A,B = linear_fit_parameters(delta_LST, gap_effect_delta, hotspot_effect_delta)

    return A, B, k
