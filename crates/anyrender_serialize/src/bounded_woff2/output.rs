use super::error::WuffErr;

/// A growing buffer whose writes and capacity requests stay within a caller's byte limit.
pub(super) struct Output {
    bytes: Vec<u8>,
    limit: usize,
}

impl Output {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn remaining(&self) -> usize {
        self.limit - self.len()
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    pub(super) fn into_vec(self) -> Vec<u8> {
        self.bytes.into_boxed_slice().into_vec()
    }

    fn reserve_write(&mut self, additional: usize) -> Result<(), WuffErr> {
        if additional > self.remaining() {
            return Err(WuffErr::OutputLimit);
        }
        let needed = self.len() + additional;
        if needed > self.bytes.capacity() {
            let capacity = needed
                .max(self.bytes.capacity().saturating_mul(2))
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.len())
                .map_err(|_| WuffErr::Allocation)?;
        }
        Ok(())
    }

    pub(super) fn extend(&mut self, bytes: &[u8]) -> Result<(), WuffErr> {
        self.reserve_write(bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    pub(super) fn extend_padded(&mut self, bytes: &[u8]) -> Result<(), WuffErr> {
        let pad = (4 - bytes.len() % 4) % 4;
        let size = bytes.len().checked_add(pad).ok_or(WuffErr::OutputLimit)?;
        self.reserve_write(size)?;
        self.bytes.extend_from_slice(bytes);
        self.bytes.resize(self.len() + pad, 0);
        Ok(())
    }

    pub(super) fn pad_to_four(&mut self) -> Result<(), WuffErr> {
        let pad = (4 - self.len() % 4) % 4;
        self.extend(&[0; 3][..pad])
    }

    pub(super) fn copy_from(&mut self, input: &mut &[u8], len: usize) -> Result<(), WuffErr> {
        let (bytes, rest) = input.split_at_checked(len).ok_or(WuffErr::GenericError)?;
        self.extend(bytes)?;
        *input = rest;
        Ok(())
    }

    pub(super) fn put_u8(&mut self, value: u8) -> Result<(), WuffErr> {
        self.extend(&[value])
    }

    pub(super) fn put_i16(&mut self, value: i16) -> Result<(), WuffErr> {
        self.extend(&value.to_be_bytes())
    }

    pub(super) fn put_u16(&mut self, value: u16) -> Result<(), WuffErr> {
        self.extend(&value.to_be_bytes())
    }

    pub(super) fn put_u32(&mut self, value: u32) -> Result<(), WuffErr> {
        self.extend(&value.to_be_bytes())
    }

    pub(super) fn with_reserved(
        &mut self,
        reserved: usize,
        write: impl FnOnce(&mut Self) -> Result<(), WuffErr>,
    ) -> Result<(), WuffErr> {
        if reserved > self.remaining() {
            return Err(WuffErr::OutputLimit);
        }
        self.limit -= reserved;
        let result = write(self);
        self.limit += reserved;
        result
    }
}
