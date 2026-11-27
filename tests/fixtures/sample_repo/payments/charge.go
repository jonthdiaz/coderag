package payments

import "errors"

// ErrDeclined is returned when the card issuer refuses a charge.
var ErrDeclined = errors.New("card declined")

// Charge is a single attempt to move money.
type Charge struct {
	AmountCents int64
	Currency    string
}

// Processor submits charges to a gateway.
type Processor struct {
	gateway string
}

// Submit sends the charge and returns the gateway reference.
func (p *Processor) Submit(c Charge) (string, error) {
	if c.AmountCents <= 0 {
		return "", ErrDeclined
	}
	return p.gateway + "-ref", nil
}

func RefundCharge(ref string) error {
	return nil
}
