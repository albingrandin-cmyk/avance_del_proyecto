import numpy as np


def interpolate_interleave_borders(
    reconstructed_img: np.ndarray,
    R: int,
    C: int,
    d_hat: int,
    outer_border_mode: str = "replicate",
) -> np.ndarray:
    """
    Remplit les bandes noires d'interleave de largeur d_hat sur l'image reconstruite :
      - Bandes internes : interpolation linéaire 1D entre bords opposés.
      - Intersections internes : interpolation bilinéaire 2D.
      - Cadre extérieur : extension par réplication du bord ('replicate') ou recadrage ('crop').
    """
    if d_hat == 0:
        return reconstructed_img.copy()

    img = reconstructed_img.astype(np.float32).copy()
    H, W, ch = img.shape

    if H % R != 0 or W % C != 0:
        raise ValueError(f"Dimensions ({H}, {W}) non divisibles par ({R}, {C}).")

    s_h = H // R
    s_w = W // C
    q = d_hat // 2           # pixels noirs en haut / à gauche de chaque cellule
    rem = d_hat - q          # pixels noirs en bas / à droite de chaque cellule

    # 1. Interpolation linéaire 1D sur les bandes VERTICALES internes (entre colonnes c et c+1)
    # Chaque bande interne a une largeur totale de d_hat = rem + q pixels
    for r in range(R):
        y0 = r * s_h + q
        y1 = (r + 1) * s_h - rem
        for c in range(C - 1):
            x_left_edge = (c + 1) * s_w - rem - 1
            x_right_edge = (c + 1) * s_w + q
            left_col = img[y0:y1, x_left_edge : x_left_edge + 1, :]
            right_col = img[y0:y1, x_right_edge : x_right_edge + 1, :]

            for k in range(1, d_hat + 1):
                alpha = k / (d_hat + 1)
                img[y0:y1, x_left_edge + k : x_left_edge + k + 1, :] = (
                    (1.0 - alpha) * left_col + alpha * right_col
                )

    # 2. Interpolation linéaire 1D sur les bandes HORIZONTALES internes (entre lignes r et r+1)
    for c in range(C):
        x0 = c * s_w + q
        x1 = (c + 1) * s_w - rem
        for r in range(R - 1):
            y_top_edge = (r + 1) * s_h - rem - 1
            y_bot_edge = (r + 1) * s_h + q
            top_row = img[y_top_edge : y_top_edge + 1, x0:x1, :]
            bot_row = img[y_bot_edge : y_bot_edge + 1, x0:x1, :]

            for k in range(1, d_hat + 1):
                alpha = k / (d_hat + 1)
                img[y_top_edge + k : y_top_edge + k + 1, x0:x1, :] = (
                    (1.0 - alpha) * top_row + alpha * bot_row
                )

    # 3. Interpolation bilinéaire 2D aux intersections internes (blocs d_hat x d_hat)
    for r in range(R - 1):
        y_top = (r + 1) * s_h - rem - 1
        y_bot = (r + 1) * s_h + q
        for c in range(C - 1):
            x_left = (c + 1) * s_w - rem - 1
            x_right = (c + 1) * s_w + q

            # Les 4 côtés de la boîte d'intersection sont déjà remplis par les étapes 1 et 2
            for dy in range(1, d_hat + 1):
                wy = dy / (d_hat + 1)
                for dx in range(1, d_hat + 1):
                    wx = dx / (d_hat + 1)
                    # Moyenne pondérée bilinéaire depuis les 4 bords de la croix
                    val_h = (1.0 - wx) * img[y_top + dy, x_left] + wx * img[y_top + dy, x_right]
                    val_v = (1.0 - wy) * img[y_top, x_left + dx] + wy * img[y_bot, x_left + dx]
                    img[y_top + dy, x_left + dx] = 0.5 * (val_h + val_v)

    # 4. Gestion du cadre extérieur (haut, bas, gauche, droite)
    if outer_border_mode == "crop":
        img = img[q : H - rem, q : W - rem, :]
    elif outer_border_mode == "replicate":
        if q > 0:
            img[:q, :, :] = img[q : q + 1, :, :]
            img[:, :q, :] = img[:, q : q + 1, :]
        if rem > 0:
            img[H - rem :, :, :] = img[H - rem - 1 : H - rem, :, :]
            img[:, W - rem :, :] = img[:, W - rem - 1 : W - rem, :]
    else:
        raise ValueError("outer_border_mode doit être 'replicate' ou 'crop'.")

    return np.clip(np.round(img), 0, 255).astype(np.uint8)
