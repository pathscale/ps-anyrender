#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WuffErr {
    GenericError,
    OutputLimit,
    Allocation,
}

impl core::fmt::Display for WuffErr {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> Result<(), core::fmt::Error> {
        match self {
            Self::GenericError => f.write_str("invalid WOFF2 data"),
            Self::OutputLimit => f.write_str("output exceeds its byte limit"),
            Self::Allocation => f.write_str("could not allocate WOFF2 output"),
        }
    }
}

impl core::error::Error for WuffErr {}

impl From<bytes::TryGetError> for WuffErr {
    fn from(_value: bytes::TryGetError) -> Self {
        Self::GenericError
    }
}

pub(crate) fn usize_will_overflow(a: usize, b: usize) -> bool {
    a.checked_add(b).is_none()
}

pub(crate) fn u32_will_overflow(a: u32, b: u32) -> bool {
    a.checked_add(b).is_none()
}

macro_rules! bail {
    () => {
        return Err(WuffErr::GenericError)
    };
}
pub(super) use bail;

macro_rules! bail_if {
    ($cond:expr) => {
        if $cond {
            return Err(WuffErr::GenericError);
        }
    };
}
pub(super) use bail_if;

macro_rules! bail_with_msg_if {
    ($cond:expr, $($msg:tt)*) => {
        bail_if!($cond)
    };
}
pub(super) use bail_with_msg_if;
