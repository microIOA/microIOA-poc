from dataclasses import dataclass, field
import numpy as np
import xarray as xr


@dataclass
class IOTable:
    Z_phi: xr.DataArray  # dims: (seller, buyer)
    F_phi: xr.DataArray  # dims: (seller, fd_category)
    ET: xr.DataArray  # dims: (impact, entity)

    Z_eur: xr.DataArray | None = None # dims: (seller, buyer)
    F_eur: xr.DataArray | None = None  # dims: (seller, fd_category)
    V: xr.DataArray | None = None  # dims: (va_category, buyer)

    # Derived quantities
    X_phi: xr.DataArray = field(init=False)  # dims: (seller,)
    X_eur: xr.DataArray | None = field(init=False, default=None)  # dims: (seller,)

    def __post_init__(self):
        # Validate dimension names
        assert self.Z_phi.dims == ('seller', 'buyer')
        assert self.F_phi.dims == ('seller', 'fd_category')
        assert self.ET.dims == ('impact', 'entity')
        # Compute total output
        self.X_phi = self.Z_phi.sum(dim='buyer') + self.F_phi.sum(dim='fd_category')
        assert self.X_phi.dims == ('seller',)

        # Same for monetary data, if it is provided
        if self.Z_eur is not None:
            assert (self.F_eur is not None and self.F_eur is not None and self.V is not None)
            assert self.Z_eur.dims == ('seller', 'buyer')
            assert self.F_eur.dims == ('seller', 'fd_category')
            assert self.V.dims == ('va_category', 'buyer')
            # total output
            self.X_eur = self.Z_eur.sum(dim='buyer') + self.F_eur.sum(dim='fd_category')
            assert self.X_eur.dims == ('seller',)
            # Check (monetary) balance. Physical balance cannot be checked.
            col_sum = self.Z_eur.sum(dim='seller') + self.V.sum(dim='va_category')  # (buyer,)
            assert np.allclose(self.X_eur.values, col_sum.values, rtol=1e-5, atol=1e-8)

    @classmethod
    def from_random_with_homogeneous_prices(
            cls,
            n_industry=3,
            n_fd_category=1,
            n_va_category=1,
            n_impact=1,
            diag_boost=None, seed=None,
    ):
        """
        Very simple random init, used to build tests on allocation methods
        """
        if seed is not None:
            np.random.seed(seed)

        # create monetary values
        Z_eur = np.random.lognormal(size=(n_industry, n_industry))
        if diag_boost is not None:
            np.fill_diagonal(Z_eur, Z_eur.diagonal() * diag_boost)

        F_eur_ini = np.random.lognormal(size=n_industry)
        V_ini = np.random.lognormal(size=n_industry)

        total_row = Z_eur.sum(axis=1) + F_eur_ini
        total_col = Z_eur.sum(axis=0) + V_ini
        total = np.maximum(total_row, total_col)

        F_eur_sum = total - Z_eur.sum(axis=1)
        F_shares = random_shares((n_industry, n_fd_category), norm_axis=1)
        F_eur = F_eur_sum[:, None] * F_shares

        V_sum = total - Z_eur.sum(axis=0)
        V_shares = random_shares((n_va_category, n_industry), norm_axis=0)
        V = V_sum[None, :] * V_shares

        # create physical values ; for this generate vector of prices per product
        # (assume homogeneous for this simple demo), then quantity_phi=quantity_eur / price
        prices = np.random.lognormal(size=n_industry)

        Z_phi = Z_eur / prices[:, None]
        F_phi = F_eur / prices[:, None]

        E = np.random.lognormal(mean=0.0, sigma=1.0, size=(n_impact, n_industry))

        return cls(
            **np_to_xr_iot(Z_phi, Z_eur, F_phi, F_eur, V, E)
        )


def random_shares(size_tuple, norm_axis):
    shares = np.random.rand(*size_tuple)
    shares /= shares.sum(axis=norm_axis, keepdims=True)
    return shares


def np_to_xr_iot(Z_phi, Z_eur, F_phi, F_eur, V, E, labels=None):
    """Format numpy data into xarray data. """
    n_industry = Z_phi.shape[0]
    n_fd_category = F_phi.shape[1]
    n_impact = E.shape[0]

    if labels is None:
        labels_ = {'industry_labels': [f"ind_{i + 1}" for i in range(n_industry)],
                  'fd_labels': [f"fd_{i + 1}" for i in range(n_fd_category)],
                  'impact_labels': [f"e_{i + 1}" for i in range(n_impact)]}

    Z_phi_ = xr.DataArray(Z_phi, dims=['seller', 'buyer'],
                         coords={'seller': labels_['industry_labels'], 'buyer': labels_['industry_labels']})
    F_phi_ = xr.DataArray(F_phi, dims=['seller', 'fd_category'],
                         coords={'seller': labels_['industry_labels'], 'fd_category': labels_['fd_labels']})
    ET_ = xr.DataArray(E, dims=['impact', 'entity'],
                      coords={'impact': labels_['impact_labels'], 'entity': labels_['industry_labels']})

    Z_eur_, F_eur_, V_ = None, None, None
    if Z_eur is not None:
        n_va_category = V.shape[0]
        labels_['va_labels'] = [f"va_{i + 1}" for i in range(n_va_category)]
        Z_eur_ = xr.DataArray(Z_eur, dims=['seller', 'buyer'],
                             coords={'seller': labels_['industry_labels'], 'buyer': labels_['industry_labels']})
        F_eur_ = xr.DataArray(F_eur, dims=['seller', 'fd_category'],
                             coords={'seller': labels_['industry_labels'], 'fd_category': labels_['fd_labels']})
        V_ = xr.DataArray(V, dims=['va_category', 'buyer'],
                         coords={'va_category': labels_['va_labels'], 'buyer': labels_['industry_labels']})

    return {'Z_phi': Z_phi_, 'Z_eur': Z_eur_, 'F_phi': F_phi_, 'F_eur': F_eur_, 'V': V_, 'ET': ET_}