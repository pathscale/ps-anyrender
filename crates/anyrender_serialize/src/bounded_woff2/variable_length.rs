/* Copyright 2015 Google Inc. All Rights Reserved.

   Distributed under MIT license.
   See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
*/

//! Helper functions for woff2 variable length types: 255UInt16 and UIntBase128

use bytes::Buf;

use crate::bounded_woff2::error::{WuffErr, bail, bail_if};

pub trait BufVariableExt {
    fn try_get_variable_255_u16(&mut self) -> Result<u16, WuffErr>;
    fn try_get_variable_128_u32(&mut self) -> Result<u32, WuffErr>;
}

impl<T: bytes::Buf> BufVariableExt for T {
    fn try_get_variable_255_u16(&mut self) -> Result<u16, WuffErr> {
        Read255UShort(self).map(|val| val as u16)
    }

    fn try_get_variable_128_u32(&mut self) -> Result<u32, WuffErr> {
        ReadBase128(self)
    }
}

// Based on section 6.1.1 of MicroType Express draft spec
pub(crate) fn Read255UShort(buf: &mut impl Buf) -> Result<u32, WuffErr> {
    const kWordCode: u8 = 253;
    const kOneMoreByteCode2: u8 = 254;
    const kOneMoreByteCode1: u8 = 255;
    const kLowestUCode: u32 = 253;

    let code = buf.try_get_u8()?;
    match code {
        kWordCode => Ok(buf.try_get_u16()? as u32),
        kOneMoreByteCode1 => Ok(buf.try_get_u8()? as u32 + kLowestUCode),
        kOneMoreByteCode2 => Ok(buf.try_get_u8()? as u32 + kLowestUCode * 2),
        _ => Ok(code as u32),
    }
}

pub(crate) fn ReadBase128(buf: &mut impl Buf) -> Result<u32, WuffErr> {
    let mut result: u32 = 0;
    for i in 0..5 {
        let code = buf.try_get_u8()?;

        // Leading zeros are invalid.
        bail_if!(i == 0 && code == 0x80);
        // If any of the top seven bits are set then we're about to overflow.
        bail_if!((result & 0xfe000000) != 0);

        result = (result << 7) | ((code & 0x7f) as u32);
        if (code & 0x80) == 0 {
            return Ok(result);
        }
    }
    // Make sure not to exceed the size bound
    bail!();
}
